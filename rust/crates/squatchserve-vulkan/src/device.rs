//! Vulkan plumbing: the device, memory, and one ordered command stream.
//!
//! - **Loader**: `libvulkan.so.1` is opened with `dlopen` at run time, so the
//!   crate builds (and the server starts with another backend) on machines
//!   without Vulkan.
//! - **Memory**: big `VkDeviceMemory` chunks, bump-allocated. Every buffer is
//!   addressed by its 64-bit device address (`VK_KHR_buffer_device_address`,
//!   core in 1.2), which the shaders receive in push constants: there are no
//!   descriptor sets. Activations go through a size-keyed pool. A chunk is
//!   freed when its last buffer is dropped, after the GPU is known to be done
//!   with it.
//! - **Commands**: ops are *recorded* into one command buffer, with a full
//!   memory barrier between dispatches, and submitted only when the host needs
//!   a result (`to_host_f32`, `synchronize`) or a batch is full. Everything
//!   runs on one queue in recording order, so a pooled buffer handed to a new
//!   op is never still in use by an old one: the barrier orders them.
//! - **Uploads** go through a host-visible staging arena and a recorded copy,
//!   so they also take their place in that order. Weights loaded at start go
//!   straight into fresh (never used) mappable memory.

use ash::vk;
use squatchserve_core::error::{Error, Result};
use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::sync::{Arc, Mutex};

pub fn vk_err(what: &str, r: vk::Result) -> Error {
    Error::backend(format!("Vulkan {what} failed: {r:?}"))
}

/// Size of an ordinary memory chunk. Bigger tensors get their own.
const CHUNK: u64 = 256 << 20;
/// Pooled activation bytes kept for reuse.
const POOL_LIMIT: u64 = 6 << 30;
/// Submit a batch once it holds this many dispatches (keeps the GPU busy
/// during long prompts without waiting).
const BATCH_DISPATCHES: usize = 384;
/// ... or after EARLY_DISPATCHES once the batch holds EARLY_GROUPS
/// workgroups (big work: reading a prompt). Long batches of big dispatches
/// ran slower than short ones (RADV, Strix Halo): reading 2,048 tokens took
/// 2.41 s with batches of 384 and 1.78 s like this (time to first token
/// 0.48 -> 0.31 s). Writing (small dispatches) keeps long batches: short
/// batches all the time cost ~4% of writing speed in submits. Measured:
/// 1,000-16,000 groups give the same prompt time; 64,000 is slower.
///
/// Writing with GGUF weights crossed EARLY_GROUPS every few dispatches
/// (about a hundred submits per token). Now, once a batch was submitted since the
/// last full wait, a batch goes early only at BUSY_GROUPS workgroups, or
/// when its dispatches average PROMPT_GROUPS_EACH (prompt reading keeps its
/// short batches): writing 18.10 -> 17.66 ms per token (64-token context);
/// a 2,048-token prompt and writing after it within the noise.
const EARLY_DISPATCHES: usize = 4;
const EARLY_GROUPS: u64 = 4096;
const BUSY_GROUPS: u64 = 16384;
const PROMPT_GROUPS_EACH: u64 = 2048;

/// Everything owned by the Vulkan device. Kept alive by every buffer (through
/// its chunk), so the device outlives the last tensor.
pub struct Shared {
    lib: *mut c_void,
    /// Keeps the loader's function table alive for the instance.
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub dev: ash::Device,
    pub queue: vk::Queue,
    /// Memory type for everything (device-local, and host-visible on Halo).
    pub mem_type: u32,
    pub mappable: bool,
    /// Host-visible, host-coherent (and cached when possible) memory for
    /// staging and read-back.
    pub host_type: u32,
    pub name: String,
    pub heap_size: u64,
    pub max_alloc: u64,
    /// Nanoseconds per timestamp tick (0: no timestamps on this queue).
    pub ts_period: f32,
    /// maxComputeWorkGroupCount: dispatches above it are refused, never cut short
    pub max_groups: [u32; 3],
    /// VK_KHR_cooperative_matrix with 16x16x16 f16 x f16 -> f32 at subgroup
    /// scope is enabled (the `gemm_cm*` kernels exist only then).
    pub coopmat: bool,
    /// f16 subnormals are kept (shaderDenormPreserveFloat16)
    pub f16_denorms: bool,
    /// Packed 4 x int8 dot products (shaderIntegerDotProduct) are enabled and
    /// done in hardware: the int8-activation GGUF kernels (`*x_*`, `quant_x8`)
    /// exist only then. SQUATCHSERVE_VK_INT_DOT=0 turns them off.
    pub int_dot: bool,
    /// (memory, buffer) pairs whose last user is gone; freed at the next full
    /// wait, when the GPU is known to be done with them.
    graveyard: Mutex<Vec<(vk::DeviceMemory, vk::Buffer)>>,
}

// SAFETY: Vulkan handles are plain values; the loaded function tables are
// immutable. Externally synchronized objects (queue, command pool) are only
// used under the `Stream` lock.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: last owner; nothing else can record or submit now.
        unsafe {
            let _ = self.dev.device_wait_idle();
            if let Ok(g) = self.graveyard.get_mut() {
                for (m, b) in g.drain(..) {
                    self.dev.destroy_buffer(b, None);
                    self.dev.free_memory(m, None);
                }
            }
            self.dev.destroy_device(None);
            self.instance.destroy_instance(None);
            libc::dlclose(self.lib);
        }
    }
}

/// One `VkDeviceMemory` with a buffer over all of it.
pub struct Chunk {
    sh: Arc<Shared>,
    mem: vk::DeviceMemory,
    pub buf: vk::Buffer,
    pub addr: u64,
    pub map: *mut u8,
    pub size: u64,
}
// SAFETY: the mapped pointer is only written for freshly allocated ranges or
// read after a full wait; see the module docs.
unsafe impl Send for Chunk {}
unsafe impl Sync for Chunk {}

impl Drop for Chunk {
    fn drop(&mut self) {
        if let Ok(mut g) = self.sh.graveyard.lock() {
            g.push((self.mem, self.buf));
        }
    }
}

/// A range of a chunk: what a `Tensor` holds.
pub struct VkBuf {
    pub chunk: Arc<Chunk>,
    pub off: u64,
    pub bytes: u64,
    pool: Option<Arc<Pool>>,
    /// True when the range has never been used by any command (so the host
    /// may write it directly).
    pub fresh: bool,
}

impl VkBuf {
    pub fn addr(&self) -> u64 {
        self.chunk.addr + self.off
    }
}

impl Drop for VkBuf {
    fn drop(&mut self) {
        if let Some(p) = &self.pool {
            p.give(self.chunk.clone(), self.off, self.bytes);
        }
    }
}

pub struct Pool {
    free: Mutex<(HashMap<u64, Vec<(Arc<Chunk>, u64)>>, u64)>,
    /// Buffers handed back so far (see `Gpu::pool_gives`).
    gives: std::sync::atomic::AtomicU64,
}

impl Pool {
    fn take(&self, bytes: u64) -> Option<(Arc<Chunk>, u64)> {
        let mut f = self.free.lock().ok()?;
        let r = f.0.get_mut(&bytes)?.pop()?;
        f.1 -= bytes;
        Some(r)
    }
    fn give(&self, chunk: Arc<Chunk>, off: u64, bytes: u64) {
        self.gives.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if let Ok(mut f) = self.free.lock()
            && f.1 + bytes <= POOL_LIMIT {
                f.1 += bytes;
                f.0.entry(bytes).or_default().push((chunk, off));
            }
    }
    pub fn clear(&self) {
        if let Ok(mut f) = self.free.lock() {
            f.0.clear();
            f.1 = 0;
        }
    }
}

/// Pool size classes: 256-byte granularity below 64 KB, then 8 steps per
/// power of two (at most 12.5% waste) so varying prompt lengths still reuse.
fn size_class(bytes: u64) -> u64 {
    let b = bytes.max(256);
    if b <= 65536 {
        return b.next_multiple_of(256);
    }
    let p = 63 - b.leading_zeros() as u64; // floor(log2)
    let step = 1u64 << (p - 3);
    b.next_multiple_of(step)
}

/// A dispatch's push constants: 8-byte slots (pointers, or u32/f32 in the low half).
#[derive(Clone, Copy)]
pub enum Arg {
    P(u64),
    U(u32),
    F(f32),
}

struct Batch {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

/// The ordered command stream plus the staging arena.
struct Stream {
    pool: vk::CommandPool,
    cur: Option<vk::CommandBuffer>,
    dispatches: usize,
    /// workgroups recorded in the current batch
    groups: u64,
    in_flight: Vec<Batch>,
    spare: Vec<Batch>,
    /// Staging arena: host-visible chunks bump-allocated, reset after a full wait.
    stage: Vec<Arc<Chunk>>,
    stage_used: u64,
    /// Staging chunks in use by recorded/submitted work: (chunk, used bytes).
    stage_busy: Vec<Arc<Chunk>>,
    /// Kernel launches recorded so far.
    pub launches: u64,
    /// Commands of any kind recorded so far (see `Gpu::recordings`).
    recordings: u64,
    /// A copy or fill was recorded after the last full barrier (see
    /// `barrier_dispatch`).
    transfer_since_full: bool,
    /// GPU timestamps around every dispatch (SQUATCHSERVE_VK_PROFILE=1).
    prof: Option<Profiler>,
}

/// Per-kernel GPU time from timestamp queries.
struct Profiler {
    pool: vk::QueryPool,
    cap: u32,
    used: u32,
    names: Vec<&'static str>,
    totals: HashMap<&'static str, (u64, f64)>,
}

const PROFILE_PAIRS: u32 = 4096;

pub struct Gpu {
    pub sh: Arc<Shared>,
    pool: Arc<Pool>,
    bump: Mutex<Option<(Arc<Chunk>, u64)>>,
    stream: Mutex<Stream>,
    pub pipes: HashMap<&'static str, (vk::Pipeline, vk::PipelineLayout)>,
    /// Full waits for the GPU so far (submitted work waited on), for profiling.
    waits: std::sync::atomic::AtomicU64,
}

type GetInstanceProcAddr = unsafe extern "system" fn(vk::Instance, *const std::ffi::c_char) -> vk::PFN_vkVoidFunction;

impl Gpu {
    pub fn new(shaders: &[(&'static str, &'static [u8])]) -> Result<Gpu> {
        // SAFETY: plain Vulkan calls with valid create-info structures; every
        // handle created here is owned by `Shared` and destroyed in its Drop.
        unsafe {
            let lib = libc::dlopen(c"libvulkan.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if lib.is_null() {
                return Err(Error::backend("can't open libvulkan.so.1 (install the Vulkan loader and a driver, e.g. Mesa RADV)"));
            }
            let sym = libc::dlsym(lib, c"vkGetInstanceProcAddr".as_ptr());
            if sym.is_null() {
                libc::dlclose(lib);
                return Err(Error::backend("libvulkan.so.1 has no vkGetInstanceProcAddr"));
            }
            let gipa: GetInstanceProcAddr = std::mem::transmute(sym);
            let entry = ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: gipa });
            let app = vk::ApplicationInfo::default().application_name(c"squatchserve").api_version(vk::API_VERSION_1_3);
            let instance = match entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) {
                Ok(i) => i,
                Err(e) => {
                    libc::dlclose(lib);
                    return Err(vk_err("create instance", e));
                }
            };
            let fail = |instance: &ash::Instance, e: Error| -> Error {
                instance.destroy_instance(None);
                libc::dlclose(lib);
                e
            };
            let pdevs = instance.enumerate_physical_devices().map_err(|e| fail(&instance, vk_err("list devices", e)))?;
            // Prefer a real GPU (integrated or discrete) over a software one.
            let want = std::env::var("SQUATCHSERVE_VULKAN_DEVICE").ok().and_then(|s| s.parse::<usize>().ok());
            let mut pick = None;
            for (i, &p) in pdevs.iter().enumerate() {
                let pr = instance.get_physical_device_properties(p);
                if pr.api_version < vk::API_VERSION_1_3 {
                    continue;
                }
                let gpu = matches!(pr.device_type, vk::PhysicalDeviceType::DISCRETE_GPU | vk::PhysicalDeviceType::INTEGRATED_GPU);
                if want == Some(i) || (want.is_none() && gpu && pick.is_none()) {
                    pick = Some(p);
                }
            }
            let Some(pdev) = pick else {
                return Err(fail(&instance, Error::backend("no Vulkan 1.3 GPU found")));
            };
            let props = instance.get_physical_device_properties(pdev);
            let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();

            // Features we need.
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
            instance.get_physical_device_features2(pdev, &mut f2);
            let base = f2.features;
            let missing: Vec<&str> = [
                (base.shader_int64 == 0, "shaderInt64"),
                (base.shader_int16 == 0, "shaderInt16"),
                (f11.storage_buffer16_bit_access == 0, "storageBuffer16BitAccess"),
                (f12.buffer_device_address == 0, "bufferDeviceAddress"),
                (f12.storage_buffer8_bit_access == 0, "storageBuffer8BitAccess"),
                (f12.shader_int8 == 0, "shaderInt8"),
                (f13.subgroup_size_control == 0, "subgroupSizeControl"),
                (f13.compute_full_subgroups == 0, "computeFullSubgroups"),
            ]
            .into_iter()
            .filter_map(|(m, n)| m.then_some(n))
            .collect();
            if !missing.is_empty() {
                return Err(fail(&instance, Error::backend(format!("{name} lacks Vulkan features: {}", missing.join(", ")))));
            }
            // Subgroup size 32 (the kernels are written for 32-wide subgroups, like CUDA warps).
            let mut sp13 = vk::PhysicalDeviceVulkan13Properties::default();
            let mut sp11 = vk::PhysicalDeviceVulkan11Properties::default();
            let mut sp12 = vk::PhysicalDeviceVulkan12Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sp13).push_next(&mut sp11).push_next(&mut sp12);
            instance.get_physical_device_properties2(pdev, &mut p2);
            let subgroup32 = sp13.min_subgroup_size <= 32 && sp13.max_subgroup_size >= 32 && sp13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
            if !subgroup32 {
                return Err(fail(&instance, Error::backend(format!("{name} can't run 32-wide subgroups in compute shaders"))));
            }
            let max_alloc = sp11.max_memory_allocation_size;
            // Matrix units through f16 cooperative matrices (optional; RADV on
            // RDNA3 has them). SQUATCHSERVE_VK_COOPMAT=0 turns them off.
            let has_ext = instance
                .enumerate_device_extension_properties(pdev)
                .map(|v| v.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::cooperative_matrix::NAME))
                .unwrap_or(false);
            let coopmat = has_ext && f12.shader_float16 != 0 && std::env::var("SQUATCHSERVE_VK_COOPMAT").map_or(true, |v| v != "0") && {
                let mut cf = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
                let mut f2c = vk::PhysicalDeviceFeatures2::default().push_next(&mut cf);
                instance.get_physical_device_features2(pdev, &mut f2c);
                let cmi = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
                let props = cmi.get_physical_device_cooperative_matrix_properties(pdev).unwrap_or_default();
                cf.cooperative_matrix != 0
                    && props.iter().any(|p| {
                        p.m_size == 16
                            && p.n_size == 16
                            && p.k_size == 16
                            && p.a_type == vk::ComponentTypeKHR::FLOAT16
                            && p.b_type == vk::ComponentTypeKHR::FLOAT16
                            && p.c_type == vk::ComponentTypeKHR::FLOAT32
                            && p.result_type == vk::ComponentTypeKHR::FLOAT32
                            && p.scope == vk::ScopeKHR::SUBGROUP
                    })
            };

            // Packed int8 dot products in hardware (RDNA3: v_dot4_i32_iu8).
            let int_dot = f13.shader_integer_dot_product != 0
                && sp13.integer_dot_product4x8_bit_packed_signed_accelerated != 0
                && std::env::var("SQUATCHSERVE_VK_INT_DOT").map_or(true, |v| v != "0");

            // A compute queue.
            let qprops = instance.get_physical_device_queue_family_properties(pdev);
            let Some(qfam) = qprops.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)) else {
                return Err(fail(&instance, Error::backend("no compute queue")));
            };
            let qfam = qfam as u32;

            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prio)];
            let feats = vk::PhysicalDeviceFeatures::default().shader_int64(true).shader_int16(true);
            let mut e11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
            let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .storage_buffer8_bit_access(true)
                .shader_int8(true)
                .shader_float16(f12.shader_float16 != 0)
                .host_query_reset(f12.host_query_reset != 0);
            let mut e13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true).compute_full_subgroups(true).shader_integer_dot_product(int_dot);
            let mut ecm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let exts = [ash::khr::cooperative_matrix::NAME.as_ptr()];
            let dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_extension_names(if coopmat { &exts } else { &[] })
                .enabled_features(&feats)
                .push_next(&mut e11)
                .push_next(&mut e12)
                .push_next(&mut e13);
            let dci = if coopmat { dci.push_next(&mut ecm) } else { dci };
            let dev = instance.create_device(pdev, &dci, None).map_err(|e| fail(&instance, vk_err("create device", e)))?;
            let queue = dev.get_device_queue(qfam, 0);
            // Memory: prefer device-local + host-visible (unified memory, or ReBAR) on the
            // biggest heap, among the types our buffers may use.
            let probe = dev
                .create_buffer(&vk::BufferCreateInfo::default().size(4096).usage(BUFFER_USAGE), None)
                .map_err(|e| fail(&instance, vk_err("probe buffer", e)))?;
            let allowed = dev.get_buffer_memory_requirements(probe).memory_type_bits;
            dev.destroy_buffer(probe, None);
            let mp = instance.get_physical_device_memory_properties(pdev);
            let types = &mp.memory_types[..mp.memory_type_count as usize];
            let heaps = &mp.memory_heaps[..mp.memory_heap_count as usize];
            use vk::MemoryPropertyFlags as M;
            let best = |need: M| -> Option<(u32, u64)> {
                types
                    .iter()
                    .enumerate()
                    .filter(|&(i, t)| allowed & (1 << i) != 0 && t.property_flags.contains(need))
                    // skip protected memory and AMD's device-coherent/uncached types
                    // (they need VK_AMD_device_coherent_memory and are slow)
                    .filter(|&(_, t)| t.property_flags.as_raw() & (M::PROTECTED.as_raw() | 0x40 | 0x80) == 0)
                    .map(|(i, t)| (i as u32, heaps[t.heap_index as usize].size))
                    // biggest heap; among equals, the type with the fewest extra flags
                    .max_by_key(|&(i, s)| (s, std::cmp::Reverse(types[i as usize].property_flags.as_raw().count_ones())))
            };
            let dl_hv = best(M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT);
            let dl = best(M::DEVICE_LOCAL);
            let host_type = best(M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED).or_else(|| best(M::HOST_VISIBLE | M::HOST_COHERENT));
            // Unified memory: the host-visible device-local heap must be big enough for the model.
            let picked = match (dl_hv, dl, host_type) {
                (Some((t, s)), Some((_, sd)), Some((h, _))) if s >= sd / 2 => Some((t, s, true, h)),
                (_, Some((t, s)), Some((h, _))) => Some((t, s, false, h)),
                _ => None,
            };
            let Some((mem_type, heap_size, mappable, host_type)) = picked else {
                dev.destroy_device(None);
                return Err(fail(&instance, Error::backend("no usable device-local and host-visible memory types")));
            };
            // Debug/tuning: force a memory type (index) for everything.
            let (mem_type, mappable) = match std::env::var("SQUATCHSERVE_VK_MEMTYPE").ok().and_then(|v| v.parse::<u32>().ok()) {
                Some(t) if (t as usize) < types.len() && allowed & (1 << t) != 0 => {
                    (t, types[t as usize].property_flags.contains(M::HOST_VISIBLE))
                }
                _ => (mem_type, mappable),
            };
            let sh = Arc::new(Shared {
                lib,
                _entry: entry,
                instance,
                pdev,
                dev,
                queue,
                mem_type,
                mappable,
                host_type,
                name,
                heap_size,
                max_alloc,
                ts_period: if qprops[qfam as usize].timestamp_valid_bits > 0 { props.limits.timestamp_period } else { 0.0 },
                max_groups: props.limits.max_compute_work_group_count,
                coopmat,
                f16_denorms: sp12.shader_denorm_preserve_float16 != 0,
                int_dot,
                graveyard: Mutex::new(Vec::new()),
            });
            let d = &sh.dev;
            let cpool = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qfam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                .map_err(|e| vk_err("command pool", e))?;
            let want_prof = std::env::var("SQUATCHSERVE_VK_PROFILE").is_ok_and(|v| v == "1") && sh.ts_period > 0.0 && f12.host_query_reset != 0;
            let prof = if want_prof {
                let pool = d
                    .create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * PROFILE_PAIRS), None)
                    .map_err(|e| vk_err("query pool", e))?;
                d.reset_query_pool(pool, 0, 2 * PROFILE_PAIRS);
                Some(Profiler { pool, cap: PROFILE_PAIRS, used: 0, names: Vec::new(), totals: HashMap::new() })
            } else {
                None
            };
            let mut pipes = HashMap::new();
            for &(pname, spv) in shaders {
                if (pname.starts_with("gemm_cm") && !coopmat) || (crate::is_int8_kernel(pname) && !int_dot) {
                    continue;
                }
                pipes.insert(pname, make_pipeline(d, pname, spv)?);
            }
            Ok(Gpu {
                sh: sh.clone(),
                pool: Arc::new(Pool { free: Mutex::new((HashMap::new(), 0)), gives: std::sync::atomic::AtomicU64::new(0) }),
                bump: Mutex::new(None),
                stream: Mutex::new(Stream {
                    pool: cpool,
                    cur: None,
                    dispatches: 0,
                    groups: 0,
                    in_flight: Vec::new(),
                    spare: Vec::new(),
                    stage: Vec::new(),
                    stage_used: 0,
                    stage_busy: Vec::new(),
                    launches: 0,
                    recordings: 0,
                    transfer_since_full: false,
                    prof,
                }),
                pipes,
                waits: std::sync::atomic::AtomicU64::new(0),
            })
        }
    }

    /// A new chunk of `size` bytes of `mem_type`.
    fn chunk(&self, size: u64, mem_type: u32) -> Result<Arc<Chunk>> {
        let d = &self.sh.dev;
        // SAFETY: valid create infos; on error everything created is destroyed.
        unsafe {
            let buf = d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(BUFFER_USAGE), None).map_err(|e| vk_err("create buffer", e))?;
            let req = d.get_buffer_memory_requirements(buf);
            if req.memory_type_bits & (1 << mem_type) == 0 {
                d.destroy_buffer(buf, None);
                return Err(Error::backend(format!("buffer can't live in memory type {mem_type} (allowed: {:#x})", req.memory_type_bits)));
            }
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type).push_next(&mut flags);
            let mem = match d.allocate_memory(&ai, None) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buf, None);
                    return Err(Error::backend(format!(
                        "out of GPU memory allocating {:.1} MB ({e:?}); free memory or use a shorter context",
                        size as f64 / 1e6
                    )));
                }
            };
            if let Err(e) = d.bind_buffer_memory(buf, mem, 0) {
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
                return Err(vk_err("bind memory", e));
            }
            let host = self.sh.instance.get_physical_device_memory_properties(self.sh.pdev).memory_types[mem_type as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
            let map = if host {
                match d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) {
                    Ok(p) => p as *mut u8,
                    Err(e) => {
                        d.destroy_buffer(buf, None);
                        d.free_memory(mem, None);
                        return Err(vk_err("map memory", e));
                    }
                }
            } else {
                std::ptr::null_mut()
            };
            let addr = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            Ok(Arc::new(Chunk { sh: self.sh.clone(), mem, buf, addr, map, size }))
        }
    }

    /// Device memory: from the pool when `pooled` and a buffer of that size
    /// class is free, else freshly bump-allocated.
    pub fn alloc(&self, bytes: usize, pooled: bool) -> Result<VkBuf> {
        let bytes = if pooled { size_class(bytes as u64) } else { (bytes as u64).max(1).next_multiple_of(256) };
        if pooled
            && let Some((chunk, off)) = self.pool.take(bytes) {
                return Ok(VkBuf { chunk, off, bytes, pool: Some(self.pool.clone()), fresh: false });
            }
        let pool = pooled.then(|| self.pool.clone());
        if bytes > CHUNK / 4 {
            if bytes > self.sh.max_alloc {
                return Err(Error::backend(format!("a {:.1} GB buffer is larger than this GPU allows in one piece", bytes as f64 / 1e9)));
            }
            let chunk = self.chunk(bytes, self.sh.mem_type).or_else(|e| {
                // out of memory: drop cached activations and try once more
                self.pool.clear();
                self.chunk(bytes, self.sh.mem_type).map_err(|_| e)
            })?;
            return Ok(VkBuf { chunk, off: 0, bytes, pool, fresh: true });
        }
        let mut b = self.bump.lock().map_err(|_| Error::backend("Vulkan allocator lock poisoned"))?;
        let need_new = match &*b {
            Some((c, used)) => used + bytes > c.size,
            None => true,
        };
        if need_new {
            let c = self.chunk(CHUNK, self.sh.mem_type).or_else(|e| {
                self.pool.clear();
                self.chunk(CHUNK, self.sh.mem_type).map_err(|_| e)
            })?;
            *b = Some((c, 0));
        }
        let (c, used) = b.as_mut().expect("bump chunk");
        let off = *used;
        *used += bytes;
        Ok(VkBuf { chunk: c.clone(), off, bytes, pool, fresh: true })
    }

    // ------------------------------------------------------------ recording

    fn begin(&self, s: &mut Stream) -> Result<vk::CommandBuffer> {
        // every recording (dispatch, copy, fill, upload) starts here
        s.recordings += 1;
        if let Some(c) = s.cur {
            return Ok(c);
        }
        let d = &self.sh.dev;
        // SAFETY: the command pool and buffers are used under the stream lock only.
        unsafe {
            let b = match s.spare.pop() {
                Some(b) => b,
                None => {
                    let cmd = d
                        .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(s.pool).command_buffer_count(1))
                        .map_err(|e| vk_err("command buffer", e))?[0];
                    let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| vk_err("fence", e))?;
                    Batch { cmd, fence }
                }
            };
            d.begin_command_buffer(b.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(|e| vk_err("begin commands", e))?;
            let cmd = b.cmd;
            s.cur = Some(cmd);
            s.spare.push(b); // remember the fence; moved to in_flight at submit
            Ok(cmd)
        }
    }

    /// Everything recorded so far happens before what is recorded next.
    fn barrier(&self, cmd: vk::CommandBuffer) {
        self.barrier_full(cmd);
    }

    /// Before a dispatch: `barrier`, or, when nothing but dispatches was
    /// recorded since the last full barrier, one between compute shaders
    /// only (all that work is compute shaders' reads and writes; a
    /// transfer's is ordered by that full barrier, which comes after it).
    fn barrier_dispatch(&self, s: &mut Stream, cmd: vk::CommandBuffer) {
        if s.transfer_since_full {
            self.barrier_full(cmd);
            s.transfer_since_full = false;
            return;
        }
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        let st = vk::PipelineStageFlags::COMPUTE_SHADER;
        // SAFETY: cmd is in the recording state (under the stream lock).
        unsafe { self.sh.dev.cmd_pipeline_barrier(cmd, st, st, vk::DependencyFlags::empty(), &mb, &[], &[]) };
    }

    fn barrier_full(&self, cmd: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
        let st = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        // SAFETY: cmd is in the recording state (under the stream lock).
        unsafe { self.sh.dev.cmd_pipeline_barrier(cmd, st, st, vk::DependencyFlags::empty(), &mb, &[], &[]) };
    }

    fn submit(&self, s: &mut Stream) -> Result<()> {
        let Some(cmd) = s.cur.take() else { return Ok(()) };
        let d = &self.sh.dev;
        let i = s.spare.iter().position(|b| b.cmd == cmd).expect("current batch");
        let b = s.spare.swap_remove(i);
        // SAFETY: cmd was begun in `begin`; the fence is unsignaled.
        unsafe {
            d.end_command_buffer(cmd).map_err(|e| vk_err("end commands", e))?;
            let cmds = [cmd];
            let si = [vk::SubmitInfo::default().command_buffers(&cmds)];
            d.queue_submit(self.sh.queue, &si, b.fence).map_err(|e| vk_err("submit", e))?;
        }
        s.in_flight.push(b);
        s.dispatches = 0;
        s.groups = 0;
        Ok(())
    }

    /// Submit what is recorded and wait for all of it; then the staging arena
    /// and the graveyard can be reused/freed.
    fn wait_all(&self, s: &mut Stream) -> Result<()> {
        self.submit(s)?;
        let d = &self.sh.dev;
        let fences: Vec<vk::Fence> = s.in_flight.iter().map(|b| b.fence).collect();
        if !fences.is_empty() {
            self.waits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: fences belong to submitted batches.
            unsafe {
                d.wait_for_fences(&fences, true, u64::MAX).map_err(|e| vk_err("wait", e))?;
                d.reset_fences(&fences).map_err(|e| vk_err("reset fences", e))?;
                for b in &s.in_flight {
                    d.reset_command_buffer(b.cmd, vk::CommandBufferResetFlags::empty()).map_err(|e| vk_err("reset commands", e))?;
                }
            }
            let done: Vec<Batch> = std::mem::take(&mut s.in_flight);
            s.spare.extend(done);
        }
        // profile: read the timestamps, add them up per kernel, reset the pool
        let period = self.sh.ts_period as f64;
        if let Some(p) = s.prof.as_mut() {
            if p.used > 0 {
                let mut ts = vec![0u64; 2 * p.used as usize];
                // SAFETY: every query below 2*used was written by finished commands.
                unsafe {
                    d.get_query_pool_results(p.pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                        .map_err(|e| vk_err("timestamps", e))?;
                    d.reset_query_pool(p.pool, 0, 2 * p.cap);
                }
                for (i, name) in p.names.drain(..).enumerate() {
                    let ns = ts[2 * i + 1].saturating_sub(ts[2 * i]) as f64 * period;
                    let e = p.totals.entry(name).or_insert((0, 0.0));
                    e.0 += 1;
                    e.1 += ns;
                }
                p.used = 0;
            }
        }
        // staging memory is free again
        s.stage_busy.clear();
        s.stage_used = 0;
        let dead: Vec<(vk::DeviceMemory, vk::Buffer)> = self.sh.graveyard.lock().map(|mut g| g.drain(..).collect()).unwrap_or_default();
        // SAFETY: the GPU has finished every submitted command, so nothing uses them.
        unsafe {
            for (m, b) in dead {
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
        }
        Ok(())
    }

    pub fn finish(&self) -> Result<()> {
        let mut s = self.stream.lock().map_err(|_| Error::backend("Vulkan stream lock poisoned"))?;
        self.wait_all(&mut s)
    }

    /// One line about the device and the memory it uses (for logs).
    pub fn describe(&self) -> String {
        // SAFETY: plain property queries.
        let mp = unsafe { self.sh.instance.get_physical_device_memory_properties(self.sh.pdev) };
        let t = mp.memory_types[self.sh.mem_type as usize];
        format!(
            "{}: memory type {} (flags {:#x}) on a {:.1} GB heap, {}mapped by the host; max single allocation {:.1} GB",
            self.sh.name,
            self.sh.mem_type,
            t.property_flags.as_raw(),
            self.sh.heap_size as f64 / 1e9,
            if self.sh.mappable { "" } else { "not " },
            self.sh.max_alloc as f64 / 1e9
        )
    }

    /// Per-kernel GPU time since the last call (profiling mode only):
    /// (kernel, launches, milliseconds), biggest first. Clears the totals.
    pub fn take_profile(&self) -> Vec<(&'static str, u64, f64)> {
        let _ = self.finish();
        let Ok(mut s) = self.stream.lock() else { return Vec::new() };
        let Some(p) = s.prof.as_mut() else { return Vec::new() };
        let mut v: Vec<(&'static str, u64, f64)> = p.totals.drain().map(|(k, (n, ns))| (k, n, ns / 1e6)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    /// Whether dispatches are being timed (SQUATCHSERVE_VK_PROFILE=1 on a
    /// queue with timestamps).
    pub fn profiling(&self) -> bool {
        self.stream.lock().map(|s| s.prof.is_some()).unwrap_or(false)
    }

    /// Full waits for the GPU so far (for profiling).
    pub fn waits(&self) -> u64 {
        self.waits.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Commands of any kind recorded so far: unchanged between two calls
    /// means nothing was recorded in between.
    pub fn recordings(&self) -> u64 {
        self.stream.lock().map(|s| s.recordings).unwrap_or(u64::MAX)
    }

    pub fn launches(&self) -> u64 {
        self.stream.lock().map(|s| s.launches).unwrap_or(0)
    }

    /// Pooled buffers handed back so far. While this hasn't moved, no buffer
    /// that recorded work may still read has been handed out again.
    pub fn pool_gives(&self) -> u64 {
        self.pool.gives.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Record one dispatch of `name` with `groups` workgroups.
    pub fn dispatch(&self, name: &str, groups: (u32, u32, u32), args: &[Arg]) -> Result<()> {
        self.dispatch_ordered(name, groups, args, true)
    }

    /// `dispatch`, with `ordered` false: no barrier before it, so it may run
    /// alongside the dispatches recorded just before it (since their last
    /// barrier). Only for a dispatch that reads nothing those wrote and
    /// writes nothing they read or write (see `VulkanBackend::gemv_skip`).
    pub fn dispatch_ordered(&self, name: &str, groups: (u32, u32, u32), args: &[Arg], ordered: bool) -> Result<()> {
        let (&kname, &(pipe, layout)) = self.pipes.get_key_value(name).ok_or_else(|| Error::backend(format!("no shader {name}")))?;
        let mg = self.sh.max_groups;
        if groups.0 > mg[0] || groups.1 > mg[1] || groups.2 > mg[2] {
            return Err(Error::backend(format!("{name}: {groups:?} workgroups is more than this GPU allows ({mg:?}); use a shorter prompt chunk")));
        }
        let mut pc = [0u8; PUSH_BYTES];
        if args.len() * 8 > PUSH_BYTES {
            return Err(Error::backend(format!("{name}: too many arguments")));
        }
        for (i, a) in args.iter().enumerate() {
            let s = &mut pc[i * 8..i * 8 + 8];
            match *a {
                Arg::P(p) => s.copy_from_slice(&p.to_le_bytes()),
                Arg::U(v) => s[..4].copy_from_slice(&v.to_le_bytes()),
                Arg::F(v) => s[..4].copy_from_slice(&v.to_le_bytes()),
            }
        }
        let mut s = self.stream.lock().map_err(|_| Error::backend("Vulkan stream lock poisoned"))?;
        // (no flush when the profiler's query pool is full: waiting here, in
        // the middle of an op, would free staging memory the op still uses;
        // dispatches past the pool's size are simply not timed)
        let cmd = self.begin(&mut s)?;
        if ordered {
            self.barrier_dispatch(&mut s, cmd);
        }
        // SAFETY: recording under the lock; the push-constant range covers PUSH_BYTES;
        // query indices are below the pool size.
        unsafe {
            let d = &self.sh.dev;
            let q = s.prof.as_mut().filter(|p| p.used < p.cap).map(|p| {
                p.used += 1;
                p.names.push(kname);
                (p.pool, 2 * (p.used - 1))
            });
            if let Some((pool, i)) = q {
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, pool, i);
            }
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            // all of it (zeros past the arguments), so no kernel can read a
            // stale value left by an earlier dispatch
            d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc[..]);
            d.cmd_dispatch(cmd, groups.0.max(1), groups.1.max(1), groups.2.max(1));
            if let Some((pool, i)) = q {
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, i + 1);
            }
        }
        s.launches += 1;
        s.dispatches += 1;
        s.groups += groups.0 as u64 * groups.1 as u64 * groups.2 as u64;
        // Early: the first batch after a full wait (the GPU is idle), big
        // batches, and prompt-sized dispatches; otherwise let a batch grow,
        // as each submit costs time on the GPU too.
        let early = s.dispatches >= EARLY_DISPATCHES
            && s.groups >= EARLY_GROUPS
            && (s.in_flight.is_empty() || s.groups >= BUSY_GROUPS || s.groups >= PROMPT_GROUPS_EACH * s.dispatches as u64);
        let go = s.dispatches >= BATCH_DISPATCHES || early;
        if go {
            self.submit(&mut s)?;
        }
        Ok(())
    }

    /// Record a buffer-to-buffer copy.
    pub fn copy(&self, src: (vk::Buffer, u64), dst: (vk::Buffer, u64), bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut s = self.stream.lock().map_err(|_| Error::backend("Vulkan stream lock poisoned"))?;
        let cmd = self.begin(&mut s)?;
        self.barrier(cmd);
        // SAFETY: ranges are inside their buffers (callers check).
        unsafe {
            self.sh.dev.cmd_copy_buffer(cmd, src.0, dst.0, &[vk::BufferCopy { src_offset: src.1, dst_offset: dst.1, size: bytes }]);
        }
        s.transfer_since_full = true;
        s.dispatches += 1;
        Ok(())
    }

    /// Record a fill with zeros (bytes a multiple of 4).
    pub fn zero(&self, b: &VkBuf) -> Result<()> {
        let mut s = self.stream.lock().map_err(|_| Error::backend("Vulkan stream lock poisoned"))?;
        let cmd = self.begin(&mut s)?;
        self.barrier(cmd);
        // SAFETY: the range is inside the chunk.
        unsafe { self.sh.dev.cmd_fill_buffer(cmd, b.chunk.buf, b.off, b.bytes, 0) };
        s.transfer_since_full = true;
        s.dispatches += 1;
        Ok(())
    }

    /// Put host bytes where recorded commands can read them, in order: a slice
    /// of the staging arena (valid until the next full wait). Returns its
    /// (buffer, offset, device address).
    pub fn stage(&self, bytes: &[u8]) -> Result<(vk::Buffer, u64, u64)> {
        let mut s = self.stream.lock().map_err(|_| Error::backend("Vulkan stream lock poisoned"))?;
        let n = (bytes.len() as u64).max(4).next_multiple_of(256);
        let fits = s.stage.last().is_some_and(|c| s.stage_used + n <= c.size);
        if !fits {
            // Retire the full chunk (kept until the next wait) and start another.
            if let Some(c) = s.stage.pop() {
                s.stage_busy.push(c);
            }
            let size = n.max(64 << 20);
            let c = self.chunk(size, self.sh.host_type)?;
            s.stage.push(c);
            s.stage_used = 0;
        }
        let c = s.stage.last().expect("staging chunk").clone();
        let off = s.stage_used;
        s.stage_used += n;
        // SAFETY: [off, off+len) lies in the mapped chunk and no submitted
        // command uses it (the arena only moves forward until a full wait).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), c.map.add(off as usize), bytes.len()) };
        Ok((c.buf, off, c.addr + off))
    }

    /// Read `bytes` from a buffer after all recorded work is done.
    pub fn read(&self, b: &VkBuf, bytes: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; bytes];
        if bytes == 0 {
            return Ok(out);
        }
        if !b.chunk.map.is_null() {
            self.finish()?;
            // SAFETY: the GPU is idle; the range lies in the mapped chunk.
            unsafe { std::ptr::copy_nonoverlapping(b.chunk.map.add(b.off as usize), out.as_mut_ptr(), bytes) };
            return Ok(out);
        }
        let tmp = self.chunk((bytes as u64).next_multiple_of(256), self.sh.host_type)?;
        self.copy((b.chunk.buf, b.off), (tmp.buf, 0), bytes as u64)?;
        self.finish()?;
        // SAFETY: as above.
        unsafe { std::ptr::copy_nonoverlapping(tmp.map, out.as_mut_ptr(), bytes) };
        Ok(out)
    }

    /// Write host bytes into a buffer: directly when it is fresh and mapped,
    /// else through the staging arena and a recorded copy.
    pub fn write(&self, b: &VkBuf, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        if b.fresh && !b.chunk.map.is_null() {
            // SAFETY: a fresh range has never been used by a command.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.chunk.map.add(b.off as usize), bytes.len()) };
            return Ok(());
        }
        // big writes in pieces so the arena stays small
        for (i, piece) in bytes.chunks(32 << 20).enumerate() {
            let (sb, so, _) = self.stage(piece)?;
            self.copy((sb, so), (b.chunk.buf, b.off + (i * (32 << 20)) as u64), piece.len() as u64)?;
            if bytes.len() > (64 << 20) {
                self.finish()?;
            }
        }
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if let Ok(mut s) = self.stream.lock() {
            let _ = self.wait_all(&mut s);
            s.stage.clear();
            // SAFETY: everything submitted has finished; pipelines and the pool are ours.
            unsafe {
                let d = &self.sh.dev;
                for b in s.spare.drain(..) {
                    d.destroy_fence(b.fence, None);
                }
                d.destroy_command_pool(s.pool, None);
                if let Some(p) = s.prof.take() {
                    d.destroy_query_pool(p.pool, None);
                }
                for (_, (p, l)) in self.pipes.drain() {
                    d.destroy_pipeline(p, None);
                    d.destroy_pipeline_layout(l, None);
                }
            }
        }
        self.pool.clear();
    }
}

const BUFFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

/// Push-constant bytes every pipeline declares (Vulkan guarantees 128).
pub const PUSH_BYTES: usize = 128;

fn make_pipeline(d: &ash::Device, name: &str, spv: &[u8]) -> Result<(vk::Pipeline, vk::PipelineLayout)> {
    if !spv.len().is_multiple_of(4) {
        return Err(Error::backend(format!("shader {name} is not SPIR-V")));
    }
    let words: Vec<u32> = spv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    // SAFETY: valid SPIR-V compiled by glslc at build time.
    unsafe {
        let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).map_err(|e| vk_err(name, e))?;
        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: PUSH_BYTES as u32 }];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None).map_err(|e| vk_err(name, e))?;
        let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
            .push_next(&mut sg);
        let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let r = d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
        d.destroy_shader_module(module, None);
        match r {
            Ok(p) => Ok((p[0], layout)),
            Err((_, e)) => {
                d.destroy_pipeline_layout(layout, None);
                Err(vk_err(&format!("pipeline {name}"), e))
            }
        }
    }
}
