//! Zero-dependency dynamic Vulkan Compute loader & SPIR-V Compute Execution Engine
//! (`vulkan-1.dll` / `libvulkan.so.1` / `libMoltenVK.dylib`).
//!
//! Discovers Vulkan-capable GPUs (AMD Radeon, Intel Arc/Iris, NVIDIA, Apple MoltenVK, Qualcomm Adreno),
//! initializes a logical compute device + command pool + SPIR-V 1.0 compute pipelines generated in
//! pure Rust ([`crate::spirv`]), and executes quantized `F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`,
//! `Q6_K`, and `IQ4_NL` matrix-vector products directly on the Vulkan GPU with **zero external crates
//! and zero Vulkan SDK dependencies**.

#![allow(clippy::manual_c_str_literals, clippy::missing_transmute_annotations)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};
use crate::quant::row_byte_size;
use crate::spirv::{
    build_spirv_flash_attn_f16, build_spirv_flash_attn_f32, build_spirv_matvec_f16,
    build_spirv_matvec_f32, build_spirv_matvec_iq4_nl, build_spirv_matvec_iq4_xs,
    build_spirv_matvec_q2_k, build_spirv_matvec_q3_k, build_spirv_matvec_q4_0,
    build_spirv_matvec_q4_k, build_spirv_matvec_q5_0, build_spirv_matvec_q5_1,
    build_spirv_matvec_q5_k, build_spirv_matvec_q6_k, build_spirv_matvec_q8_0,
};

type VkResult = i32;
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandPool = *mut c_void;
type VkCommandBuffer = *mut c_void;
type VkShaderModule = u64;
type VkDescriptorSetLayout = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
type VkPipelineCache = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkFence = u64;
type VkDeviceSize = u64;

const VK_SUCCESS: VkResult = 0;
const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x0000_0001;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 2;

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const u8,
    application_version: u32,
    p_engine_name: *const u8,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const u8,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceLimits {
    _opaque: [u8; 504],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceSparseProperties {
    _opaque: [u32; 5],
}

#[repr(C)]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [u8; 256],
    pipeline_cache_uuid: [u8; 16],
    limits: VkPhysicalDeviceLimits,
    sparse_properties: VkPhysicalDeviceSparseProperties,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryType {
    property_flags: u32,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryHeap {
    size: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkQueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const u8,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const u8,
    p_enabled_features: *const c_void,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    p_immutable_samplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const c_void,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: VkShaderModule,
    p_name: *const u8,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const c_void,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: VkDeviceSize,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Default)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: VkDeviceSize,
    memory_type_index: u32,
}

#[repr(C)]
struct VkBufferCopy {
    src_offset: VkDeviceSize,
    dst_offset: VkDeviceSize,
    size: VkDeviceSize,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

/// Discovered Vulkan compute adapter metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanDeviceInfo {
    pub device_name: String,
    pub vendor_id: u32,
    pub device_type: u32,
    pub api_version: u32,
    pub device_local_vram_bytes: u64,
    pub compute_queue_family: u32,
}

impl VulkanDeviceInfo {
    pub fn vendor_name(&self) -> &'static str {
        match self.vendor_id {
            0x10DE => "NVIDIA",
            0x1002 => "AMD",
            0x8086 => "Intel",
            0x106B => "Apple",
            0x5143 => "Qualcomm",
            0x13B5 => "ARM",
            _ => "Other",
        }
    }
}

struct VkComputeFns {
    vk_destroy_instance: unsafe extern "C" fn(VkInstance, *const c_void),
    vk_destroy_device: unsafe extern "C" fn(VkDevice, *const c_void),
    vk_create_buffer:
        unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult,
    vk_destroy_buffer: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
    vk_get_buffer_mem_reqs: unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
    vk_allocate_memory:
        unsafe extern "C" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult,
    vk_free_memory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
    vk_bind_buffer_memory: unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult,
    vk_map_memory: unsafe extern "C" fn(
        VkDevice,
        VkDeviceMemory,
        VkDeviceSize,
        VkDeviceSize,
        u32,
        *mut *mut c_void,
    ) -> VkResult,
    vk_unmap_memory: unsafe extern "C" fn(VkDevice, VkDeviceMemory),
    vk_update_descriptor_sets:
        unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    vk_begin_command_buffer: unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult,
    vk_end_command_buffer: unsafe extern "C" fn(VkCommandBuffer) -> VkResult,
    vk_cmd_bind_pipeline: unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline),
    vk_cmd_bind_descriptor_sets: unsafe extern "C" fn(
        VkCommandBuffer,
        u32,
        VkPipelineLayout,
        u32,
        u32,
        *const VkDescriptorSet,
        u32,
        *const u32,
    ),
    vk_cmd_dispatch: unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32),
    vk_cmd_copy_buffer: Option<
        unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy),
    >,
    vk_queue_submit: unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult,
    vk_queue_wait_idle: unsafe extern "C" fn(VkQueue) -> VkResult,
    vk_destroy_pipeline: unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void),
    vk_destroy_pipeline_layout: unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void),
    vk_destroy_descriptor_set_layout: unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
    vk_destroy_descriptor_pool: unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void),
    vk_destroy_command_pool: unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void),
}

#[derive(Default)]
struct VkBufferAlloc {
    buf: VkBuffer,
    mem: VkDeviceMemory,
    cap: usize,
}

struct VkComputeState {
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    ds_layout: VkDescriptorSetLayout,
    pipe_layout: VkPipelineLayout,
    desc_pool: VkDescriptorPool,
    desc_set: VkDescriptorSet,
    pipe_f32: VkPipeline,
    pipe_f16: VkPipeline,
    pipe_q8_0: VkPipeline,
    pipe_q4_0: VkPipeline,
    pipe_q5_0: VkPipeline,
    pipe_q5_1: VkPipeline,
    pipe_q2_k: VkPipeline,
    pipe_q3_k: VkPipeline,
    pipe_q4_k: VkPipeline,
    pipe_q5_k: VkPipeline,
    pipe_q6_k: VkPipeline,
    pipe_iq4_nl: VkPipeline,
    pipe_iq4_xs: VkPipeline,
    pipe_flash_attn_f32: VkPipeline,
    pipe_flash_attn_f16: VkPipeline,
    mem_props: VkPhysicalDeviceMemoryProperties,
    buf_w: VkBufferAlloc,
    buf_x: VkBufferAlloc,
    buf_y: VkBufferAlloc,
    buf_p: VkBufferAlloc,
    /// Persistent content-addressed `DEVICE_LOCAL` VRAM weight cache `(byte_len, fingerprint_128)`
    /// avoiding repeat PCIe uploads on every decoded token.
    weight_cache: HashMap<(usize, u128), VkBufferAlloc>,
    weight_cache_bytes: usize,
    weight_cache_budget: usize,
    weight_cache_hits: u64,
    weight_cache_misses: u64,
    bound_w_buf: VkBuffer,
    fns: VkComputeFns,
}

unsafe impl Send for VkComputeState {}

impl Drop for VkComputeState {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fns.vk_queue_wait_idle)(self.queue);
            for (_, entry) in self.weight_cache.drain() {
                if entry.buf != 0 {
                    (self.fns.vk_destroy_buffer)(self.device, entry.buf, std::ptr::null());
                }
                if entry.mem != 0 {
                    (self.fns.vk_free_memory)(self.device, entry.mem, std::ptr::null());
                }
            }
            for b in [&mut self.buf_w, &mut self.buf_x, &mut self.buf_y, &mut self.buf_p] {
                if b.buf != 0 {
                    (self.fns.vk_destroy_buffer)(self.device, b.buf, std::ptr::null());
                }
                if b.mem != 0 {
                    (self.fns.vk_free_memory)(self.device, b.mem, std::ptr::null());
                }
            }
            for pipe in [
                self.pipe_f32,
                self.pipe_f16,
                self.pipe_q8_0,
                self.pipe_q4_0,
                self.pipe_q5_0,
                self.pipe_q5_1,
                self.pipe_q2_k,
                self.pipe_q3_k,
                self.pipe_q4_k,
                self.pipe_q5_k,
                self.pipe_q6_k,
                self.pipe_iq4_nl,
                self.pipe_iq4_xs,
                self.pipe_flash_attn_f32,
                self.pipe_flash_attn_f16,
            ] {
                if pipe != 0 {
                    (self.fns.vk_destroy_pipeline)(self.device, pipe, std::ptr::null());
                }
            }
            if self.pipe_layout != 0 {
                (self.fns.vk_destroy_pipeline_layout)(self.device, self.pipe_layout, std::ptr::null());
            }
            if self.desc_pool != 0 {
                (self.fns.vk_destroy_descriptor_pool)(self.device, self.desc_pool, std::ptr::null());
            }
            if self.ds_layout != 0 {
                (self.fns.vk_destroy_descriptor_set_layout)(
                    self.device,
                    self.ds_layout,
                    std::ptr::null(),
                );
            }
            if !self.cmd_pool.is_null() {
                (self.fns.vk_destroy_command_pool)(self.device, self.cmd_pool, std::ptr::null());
            }
            if !self.device.is_null() {
                (self.fns.vk_destroy_device)(self.device, std::ptr::null());
            }
            if !self.instance.is_null() {
                (self.fns.vk_destroy_instance)(self.instance, std::ptr::null());
            }
        }
    }
}

/// Live Vulkan Compute accelerator supporting AMD, Intel, NVIDIA, and Apple MoltenVK.
pub struct VulkanAccelerator {
    devices: Vec<VulkanDeviceInfo>,
    compute: Option<Mutex<VkComputeState>>,
}

unsafe impl Send for VulkanAccelerator {}
unsafe impl Sync for VulkanAccelerator {}

impl VulkanAccelerator {
    /// Dynamically loads the OS Vulkan ICD loader (`vulkan-1.dll` / `libvulkan.so.1` / `libMoltenVK.dylib`),
    /// enumerates all compute-capable physical GPUs, and initializes SPIR-V compute pipelines on
    /// the primary GPU.
    pub fn try_init() -> Option<Self> {
        unsafe {
            let lib = load_vulkan_library()?;
            let vk_create_instance: unsafe extern "C" fn(
                *const VkInstanceCreateInfo,
                *const c_void,
                *mut VkInstance,
            ) -> VkResult = std::mem::transmute(get_symbol(lib, b"vkCreateInstance\0")?);
            let vk_destroy_instance: unsafe extern "C" fn(VkInstance, *const c_void) =
                std::mem::transmute(get_symbol(lib, b"vkDestroyInstance\0")?);
            let vk_enumerate_physical_devices: unsafe extern "C" fn(
                VkInstance,
                *mut u32,
                *mut VkPhysicalDevice,
            ) -> VkResult =
                std::mem::transmute(get_symbol(lib, b"vkEnumeratePhysicalDevices\0")?);
            let vk_get_props: unsafe extern "C" fn(
                VkPhysicalDevice,
                *mut VkPhysicalDeviceProperties,
            ) = std::mem::transmute(get_symbol(lib, b"vkGetPhysicalDeviceProperties\0")?);
            let vk_get_mem_props: unsafe extern "C" fn(
                VkPhysicalDevice,
                *mut VkPhysicalDeviceMemoryProperties,
            ) = std::mem::transmute(get_symbol(
                lib,
                b"vkGetPhysicalDeviceMemoryProperties\0",
            )?);
            let vk_get_queue_props: unsafe extern "C" fn(
                VkPhysicalDevice,
                *mut u32,
                *mut VkQueueFamilyProperties,
            ) = std::mem::transmute(get_symbol(
                lib,
                b"vkGetPhysicalDeviceQueueFamilyProperties\0",
            )?);

            let app_info = VkApplicationInfo {
                s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                p_next: std::ptr::null(),
                p_application_name: b"Cipanion\0".as_ptr(),
                application_version: 1,
                p_engine_name: b"CipanionCompute\0".as_ptr(),
                engine_version: 1,
                api_version: (1 << 22) | (1 << 12), // Vulkan 1.1
            };
            let create_info = VkInstanceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                p_application_info: &app_info,
                enabled_layer_count: 0,
                pp_enabled_layer_names: std::ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: std::ptr::null(),
            };

            let mut instance: VkInstance = std::ptr::null_mut();
            if vk_create_instance(&create_info, std::ptr::null(), &mut instance) != VK_SUCCESS
                || instance.is_null()
            {
                return None;
            }

            let mut count = 0u32;
            let rc = vk_enumerate_physical_devices(instance, &mut count, std::ptr::null_mut());
            if rc != VK_SUCCESS || count == 0 {
                vk_destroy_instance(instance, std::ptr::null());
                return None;
            }

            let mut raw_devs = vec![std::ptr::null_mut(); count as usize];
            if vk_enumerate_physical_devices(instance, &mut count, raw_devs.as_mut_ptr())
                != VK_SUCCESS
            {
                vk_destroy_instance(instance, std::ptr::null());
                return None;
            }

            let mut devices = Vec::with_capacity(raw_devs.len());
            let mut phys_handles: Vec<(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties, u32)> =
                Vec::with_capacity(raw_devs.len());

            for dev in raw_devs {
                let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
                vk_get_props(dev, &mut props);

                let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
                vk_get_mem_props(dev, &mut mem_props);

                let mut q_count = 0u32;
                vk_get_queue_props(dev, &mut q_count, std::ptr::null_mut());
                let mut q_props =
                    vec![VkQueueFamilyProperties::default(); q_count as usize];
                if q_count > 0 {
                    vk_get_queue_props(dev, &mut q_count, q_props.as_mut_ptr());
                }

                let compute_queue_family = q_props
                    .iter()
                    .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 && q.queue_count > 0);
                let Some(queue_idx) = compute_queue_family else {
                    continue;
                };

                let mut seen_heaps = [false; 16];
                let mut device_local_vram_bytes = 0u64;
                for mtype in mem_props
                    .memory_types
                    .iter()
                    .take(mem_props.memory_type_count as usize)
                {
                    if (mtype.property_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 {
                        let h_idx = mtype.heap_index as usize;
                        if h_idx < mem_props.memory_heap_count as usize && !seen_heaps[h_idx] {
                            seen_heaps[h_idx] = true;
                            device_local_vram_bytes = device_local_vram_bytes
                                .saturating_add(mem_props.memory_heaps[h_idx].size);
                        }
                    }
                }

                let name_len = props
                    .device_name
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(props.device_name.len());
                let device_name = String::from_utf8_lossy(&props.device_name[..name_len])
                    .trim()
                    .to_owned();

                devices.push(VulkanDeviceInfo {
                    device_name,
                    vendor_id: props.vendor_id,
                    device_type: props.device_type,
                    api_version: props.api_version,
                    device_local_vram_bytes,
                    compute_queue_family: queue_idx as u32,
                });
                phys_handles.push((dev, mem_props, queue_idx as u32));
            }

            if devices.is_empty() {
                vk_destroy_instance(instance, std::ptr::null());
                return None;
            }

            // Pick best discrete / highest-VRAM physical device for SPIR-V compute execution.
            let best_idx = devices
                .iter()
                .enumerate()
                .max_by_key(|(_, d)| (d.device_type == 2, d.device_local_vram_bytes))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let (phys_dev, best_mem_props, q_fam) = phys_handles[best_idx];

            let best_vram = devices[best_idx].device_local_vram_bytes;
            let compute = init_vulkan_compute(
                lib,
                instance,
                phys_dev,
                best_mem_props,
                best_vram,
                q_fam,
                vk_destroy_instance,
            )
            .map(Mutex::new);

            if compute.is_none() {
                vk_destroy_instance(instance, std::ptr::null());
            }

            Some(Self { devices, compute })
        }
    }

    #[inline]
    pub fn devices(&self) -> &[VulkanDeviceInfo] {
        &self.devices
    }

    pub fn primary_device(&self) -> Option<&VulkanDeviceInfo> {
        self.devices
            .iter()
            .max_by_key(|d| (d.device_type == 2, d.device_local_vram_bytes))
    }

    /// Returns `true` when the SPIR-V compute pipelines compiled and are ready for live execution.
    pub fn has_compute_pipeline(&self) -> bool {
        self.compute.is_some()
    }

    /// Returns `(hits, misses, resident_bytes)` for the persistent Vulkan `DEVICE_LOCAL` weight cache.
    pub fn vram_cache_stats(&self) -> (u64, u64, usize) {
        let Some(ref comp_mtx) = self.compute else {
            return (0, 0, 0);
        };
        let st = comp_mtx.lock().unwrap_or_else(|e| e.into_inner());
        (
            st.weight_cache_hits,
            st.weight_cache_misses,
            st.weight_cache_bytes,
        )
    }

    pub const fn supports_type(&self, ty: GgmlType) -> bool {
        matches!(
            ty,
            GgmlType::F32
                | GgmlType::F16
                | GgmlType::Q8_0
                | GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q2_K
                | GgmlType::Q3_K
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ4_NL
                | GgmlType::IQ4_XS
        )
    }

    /// Executes `out = W * x` directly on the Vulkan GPU using pure-Rust SPIR-V compute shaders
    /// (`F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, and `IQ4_NL`).
    pub fn matvec(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let Some(ref comp_mtx) = self.compute else {
            return Err(ComputeError::InvalidConfig(
                "Vulkan compute pipeline unavailable on this adapter",
            ));
        };
        if !self.supports_type(weight_type) {
            return Err(ComputeError::UnsupportedQuantType(weight_type));
        }
        if x.len() != n_cols || out.len() != n_rows {
            return Err(ComputeError::DimensionMismatch {
                context: "VulkanAccelerator::matvec",
                expected: n_rows,
                actual: out.len(),
            });
        }
        let stride = row_byte_size(weight_type, n_cols)?;
        if weight_bytes.len() != n_rows * stride {
            return Err(ComputeError::InvalidBufferSize {
                context: "VulkanAccelerator::matvec weights",
                expected: n_rows * stride,
                actual: weight_bytes.len(),
            });
        }
        if n_rows == 0 || n_cols == 0 {
            return Ok(());
        }

        let mut st = comp_mtx.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            // Pad weight buffer to 4-byte multiple so SPIR-V u32[] loads are always in-bounds.
            let w_size = weight_bytes.len().next_multiple_of(4).max(16);
            let x_size = std::mem::size_of_val(x).max(16);
            let y_size = std::mem::size_of_val(out).max(16);
            let p_size = 16usize;

            let st_ref = &mut *st;
            let device = st_ref.device;
            let queue = st_ref.queue;
            let cmd_buf = st_ref.cmd_buf;
            let mem_props = &st_ref.mem_props;
            let fns = &st_ref.fns;

            let mut resized = false;
            resized |= ensure_vk_buf(
                fns,
                device,
                mem_props,
                &mut st_ref.buf_x,
                x_size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            )?;
            resized |= ensure_vk_buf(
                fns,
                device,
                mem_props,
                &mut st_ref.buf_y,
                y_size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            )?;
            resized |= ensure_vk_buf(
                fns,
                device,
                mem_props,
                &mut st_ref.buf_p,
                p_size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            )?;

            // Resolve persistent DEVICE_LOCAL VRAM weight buffer (upload once per unique tensor!).
            let w_key = (weight_bytes.len(), vk_weight_fingerprint(weight_bytes));
            let cached_pair = st_ref.weight_cache.get(&w_key).map(|c| (c.buf, c.cap));
            let (active_w_buf, active_w_cap) = if let Some((cbuf, ccap)) = cached_pair {
                st_ref.weight_cache_hits = st_ref.weight_cache_hits.saturating_add(1);
                (cbuf, ccap)
            } else {
                st_ref.weight_cache_misses = st_ref.weight_cache_misses.saturating_add(1);
                resized |= ensure_vk_buf(
                    fns,
                    device,
                    mem_props,
                    &mut st_ref.buf_w,
                    w_size,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                )?;
                upload_vk_buf(fns, device, &st_ref.buf_w, weight_bytes)?;

                if w_size <= st_ref.weight_cache_budget && fns.vk_cmd_copy_buffer.is_some() {
                    if st_ref.weight_cache.len() >= 256
                        || st_ref.weight_cache_bytes.saturating_add(w_size)
                            > st_ref.weight_cache_budget
                    {
                        for (_, entry) in st_ref.weight_cache.drain() {
                            if entry.buf != 0 {
                                (fns.vk_destroy_buffer)(device, entry.buf, std::ptr::null());
                            }
                            if entry.mem != 0 {
                                (fns.vk_free_memory)(device, entry.mem, std::ptr::null());
                            }
                        }
                        st_ref.weight_cache_bytes = 0;
                        st_ref.bound_w_buf = 0;
                    }
                    if let Ok(dev_slot) = alloc_device_local_vk_buf(fns, device, mem_props, w_size) {
                        if copy_vk_buf_sync(
                            fns,
                            queue,
                            cmd_buf,
                            st_ref.buf_w.buf,
                            dev_slot.buf,
                            w_size as u64,
                        )
                        .is_ok()
                        {
                            let buf_h = dev_slot.buf;
                            let cap = dev_slot.cap;
                            st_ref.weight_cache_bytes =
                                st_ref.weight_cache_bytes.saturating_add(cap);
                            st_ref.weight_cache.insert(w_key, dev_slot);
                            (buf_h, cap)
                        } else {
                            (fns.vk_destroy_buffer)(device, dev_slot.buf, std::ptr::null());
                            (fns.vk_free_memory)(device, dev_slot.mem, std::ptr::null());
                            (st_ref.buf_w.buf, st_ref.buf_w.cap)
                        }
                    } else {
                        (st_ref.buf_w.buf, st_ref.buf_w.cap)
                    }
                } else {
                    (st_ref.buf_w.buf, st_ref.buf_w.cap)
                }
            };

            if resized || st.bound_w_buf != active_w_buf {
                let infos = [
                    VkDescriptorBufferInfo {
                        buffer: active_w_buf,
                        offset: 0,
                        range: active_w_cap as u64,
                    },
                    VkDescriptorBufferInfo {
                        buffer: st.buf_x.buf,
                        offset: 0,
                        range: st.buf_x.cap as u64,
                    },
                    VkDescriptorBufferInfo {
                        buffer: st.buf_y.buf,
                        offset: 0,
                        range: st.buf_y.cap as u64,
                    },
                    VkDescriptorBufferInfo {
                        buffer: st.buf_p.buf,
                        offset: 0,
                        range: st.buf_p.cap as u64,
                    },
                ];
                let writes = [
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: std::ptr::null(),
                        dst_set: st.desc_set,
                        dst_binding: 0,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: std::ptr::null(),
                        p_buffer_info: &infos[0],
                        p_texel_buffer_view: std::ptr::null(),
                    },
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: std::ptr::null(),
                        dst_set: st.desc_set,
                        dst_binding: 1,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: std::ptr::null(),
                        p_buffer_info: &infos[1],
                        p_texel_buffer_view: std::ptr::null(),
                    },
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: std::ptr::null(),
                        dst_set: st.desc_set,
                        dst_binding: 2,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: std::ptr::null(),
                        p_buffer_info: &infos[2],
                        p_texel_buffer_view: std::ptr::null(),
                    },
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: std::ptr::null(),
                        dst_set: st.desc_set,
                        dst_binding: 3,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: std::ptr::null(),
                        p_buffer_info: &infos[3],
                        p_texel_buffer_view: std::ptr::null(),
                    },
                ];
                (st.fns.vk_update_descriptor_sets)(
                    st.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    std::ptr::null(),
                );
                st.bound_w_buf = active_w_buf;
            }

            // Upload X and Params into host-coherent Vulkan storage buffers (weights are already resident!).
            let x_bytes = std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x));
            upload_vk_buf(&st.fns, st.device, &st.buf_x, x_bytes)?;
            let params: [u32; 2] = [n_rows as u32, n_cols as u32];
            let p_bytes = std::slice::from_raw_parts(params.as_ptr() as *const u8, 8);
            upload_vk_buf(&st.fns, st.device, &st.buf_p, p_bytes)?;

            let pipe = match weight_type {
                GgmlType::F32 => st.pipe_f32,
                GgmlType::F16 => st.pipe_f16,
                GgmlType::Q8_0 => st.pipe_q8_0,
                GgmlType::Q4_0 => st.pipe_q4_0,
                GgmlType::Q5_0 => st.pipe_q5_0,
                GgmlType::Q5_1 => st.pipe_q5_1,
                GgmlType::Q2_K => st.pipe_q2_k,
                GgmlType::Q3_K => st.pipe_q3_k,
                GgmlType::Q4_K => st.pipe_q4_k,
                GgmlType::Q5_K => st.pipe_q5_k,
                GgmlType::Q6_K => st.pipe_q6_k,
                GgmlType::IQ4_NL => st.pipe_iq4_nl,
                GgmlType::IQ4_XS => st.pipe_iq4_xs,
                other => return Err(ComputeError::UnsupportedQuantType(other)),
            };

            let begin_info = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: std::ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: std::ptr::null(),
            };
            if (st.fns.vk_begin_command_buffer)(st.cmd_buf, &begin_info) != VK_SUCCESS {
                return Err(ComputeError::InvalidConfig("vkBeginCommandBuffer failed"));
            }
            (st.fns.vk_cmd_bind_pipeline)(st.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            (st.fns.vk_cmd_bind_descriptor_sets)(
                st.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                st.pipe_layout,
                0,
                1,
                &st.desc_set,
                0,
                std::ptr::null(),
            );
            let groups_x = (n_rows as u32).div_ceil(64).max(1);
            (st.fns.vk_cmd_dispatch)(st.cmd_buf, groups_x, 1, 1);
            if (st.fns.vk_end_command_buffer)(st.cmd_buf) != VK_SUCCESS {
                return Err(ComputeError::InvalidConfig("vkEndCommandBuffer failed"));
            }

            let submit_info = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: std::ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: std::ptr::null(),
                p_wait_dst_stage_mask: std::ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &st.cmd_buf,
                signal_semaphore_count: 0,
                p_signal_semaphores: std::ptr::null(),
            };
            if (st.fns.vk_queue_submit)(st.queue, 1, &submit_info, 0) != VK_SUCCESS
                || (st.fns.vk_queue_wait_idle)(st.queue) != VK_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("Vulkan compute queue submit failed"));
            }

            // Read back Y output.
            let mut mapped: *mut c_void = std::ptr::null_mut();
            let y_bytes_len = std::mem::size_of_val(out);
            if (st.fns.vk_map_memory)(
                st.device,
                st.buf_y.mem,
                0,
                y_bytes_len as u64,
                0,
                &mut mapped,
            ) != VK_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("vkMapMemory readback failed"));
            }
            std::ptr::copy_nonoverlapping(mapped as *const f32, out.as_mut_ptr(), n_rows);
            (st.fns.vk_unmap_memory)(st.device, st.buf_y.mem);
            Ok(())
        }
    }

    /// Executes GQA Online-Softmax FlashAttention (`F32` or `F16` KV-cache) natively on the
    /// Vulkan 1.1+ GPU using pure-Rust SPIR-V 1.0 compute shaders (`GLSL.std.450`).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention(
        &self,
        is_f16: bool,
        q: &[f32],
        k_bytes: &[u8],
        v_bytes: &[u8],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_t: usize,
        attend_len: usize,
        scale: f32,
        logit_softcap: Option<f32>,
        out: &mut [f32],
    ) -> Result<()> {
        if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || (is_f16 && (head_dim & 1) != 0) {
            return Err(ComputeError::InvalidConfig(
                "VulkanAccelerator::flash_attention invalid geometry",
            ));
        }
        if q.len() != n_heads * head_dim || out.len() != n_heads * head_dim {
            return Err(ComputeError::DimensionMismatch {
                context: "VulkanAccelerator::flash_attention",
                expected: n_heads * head_dim,
                actual: out.len(),
            });
        }
        if k_bytes.len() != v_bytes.len() || k_bytes.is_empty() {
            return Err(ComputeError::InvalidBufferSize {
                context: "VulkanAccelerator::flash_attention K/V",
                expected: k_bytes.len(),
                actual: v_bytes.len(),
            });
        }
        let Some(state_mtx) = &self.compute else {
            return Err(ComputeError::InvalidConfig(
                "Vulkan compute pipeline unavailable on this device",
            ));
        };
        let mut st = state_mtx
            .lock()
            .map_err(|_| ComputeError::InvalidConfig("Vulkan compute mutex poisoned"))?;

        let kv_total_bytes = k_bytes.len().saturating_add(v_bytes.len()).max(16);
        let q_size = std::mem::size_of_val(q).max(16);
        let o_size = std::mem::size_of_val(out).max(16);
        let p_size = 32usize; // 8 * u32

        unsafe {
            let st_ref = &mut *st;
            let fns = &st_ref.fns;
            let device = st_ref.device;
            let mem_props = &st_ref.mem_props;

            ensure_vk_buf(
                fns,
                device,
                mem_props,
                &mut st_ref.buf_w,
                kv_total_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            )?;
            ensure_vk_buf(
                fns,
                device,
                mem_props,
                &mut st_ref.buf_x,
                q_size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            )?;
            ensure_vk_buf(
                fns,
                device,
                mem_props,
                &mut st_ref.buf_y,
                o_size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            )?;
            ensure_vk_buf(
                fns,
                device,
                mem_props,
                &mut st_ref.buf_p,
                p_size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            )?;

            // Upload [K, V] contiguously into staging buf_w.
            let mut kv_mapped: *mut c_void = std::ptr::null_mut();
            if (fns.vk_map_memory)(
                device,
                st_ref.buf_w.mem,
                0,
                kv_total_bytes as u64,
                0,
                &mut kv_mapped,
            ) != VK_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "vkMapMemory KV upload failed",
                ));
            }
            std::ptr::copy_nonoverlapping(k_bytes.as_ptr(), kv_mapped as *mut u8, k_bytes.len());
            std::ptr::copy_nonoverlapping(
                v_bytes.as_ptr(),
                (kv_mapped as *mut u8).add(k_bytes.len()),
                v_bytes.len(),
            );
            (fns.vk_unmap_memory)(device, st_ref.buf_w.mem);

            let q_bytes =
                std::slice::from_raw_parts(q.as_ptr() as *const u8, std::mem::size_of_val(q));
            upload_vk_buf(fns, device, &st_ref.buf_x, q_bytes)?;

            let v_offset_units = (k_bytes.len() / 4) as u32;
            let params: [u32; 8] = [
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                start_t as u32,
                attend_len as u32,
                v_offset_units,
                scale.to_bits(),
                logit_softcap.unwrap_or(0.0).to_bits(),
            ];
            let p_bytes = std::slice::from_raw_parts(params.as_ptr() as *const u8, 32);
            upload_vk_buf(fns, device, &st_ref.buf_p, p_bytes)?;

            // Bind buf_w (KV), buf_x (Q), buf_y (OUT), buf_p (Params) to descriptor set 0.
            let infos = [
                VkDescriptorBufferInfo {
                    buffer: st.buf_w.buf,
                    offset: 0,
                    range: st.buf_w.cap as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: st.buf_x.buf,
                    offset: 0,
                    range: st.buf_x.cap as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: st.buf_y.buf,
                    offset: 0,
                    range: st.buf_y.cap as u64,
                },
                VkDescriptorBufferInfo {
                    buffer: st.buf_p.buf,
                    offset: 0,
                    range: st.buf_p.cap as u64,
                },
            ];
            let writes = [
                VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: std::ptr::null(),
                    dst_set: st.desc_set,
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: std::ptr::null(),
                    p_buffer_info: &infos[0],
                    p_texel_buffer_view: std::ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: std::ptr::null(),
                    dst_set: st.desc_set,
                    dst_binding: 1,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: std::ptr::null(),
                    p_buffer_info: &infos[1],
                    p_texel_buffer_view: std::ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: std::ptr::null(),
                    dst_set: st.desc_set,
                    dst_binding: 2,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: std::ptr::null(),
                    p_buffer_info: &infos[2],
                    p_texel_buffer_view: std::ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: std::ptr::null(),
                    dst_set: st.desc_set,
                    dst_binding: 3,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: std::ptr::null(),
                    p_buffer_info: &infos[3],
                    p_texel_buffer_view: std::ptr::null(),
                },
            ];
            (st.fns.vk_update_descriptor_sets)(
                st.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                std::ptr::null(),
            );
            // Force next matvec to re-bind its weight cache buffer cleanly.
            st.bound_w_buf = 0;

            let pipe = if is_f16 {
                st.pipe_flash_attn_f16
            } else {
                st.pipe_flash_attn_f32
            };
            let begin_info = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: std::ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: std::ptr::null(),
            };
            if (st.fns.vk_begin_command_buffer)(st.cmd_buf, &begin_info) != VK_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "vkBeginCommandBuffer flash_attn failed",
                ));
            }
            (st.fns.vk_cmd_bind_pipeline)(st.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            (st.fns.vk_cmd_bind_descriptor_sets)(
                st.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                st.pipe_layout,
                0,
                1,
                &st.desc_set,
                0,
                std::ptr::null(),
            );
            (st.fns.vk_cmd_dispatch)(st.cmd_buf, n_heads as u32, 1, 1);
            if (st.fns.vk_end_command_buffer)(st.cmd_buf) != VK_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "vkEndCommandBuffer flash_attn failed",
                ));
            }

            let submit_info = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: std::ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: std::ptr::null(),
                p_wait_dst_stage_mask: std::ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &st.cmd_buf,
                signal_semaphore_count: 0,
                p_signal_semaphores: std::ptr::null(),
            };
            if (st.fns.vk_queue_submit)(st.queue, 1, &submit_info, 0) != VK_SUCCESS
                || (st.fns.vk_queue_wait_idle)(st.queue) != VK_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "Vulkan flash_attn queue submit failed",
                ));
            }

            let mut mapped: *mut c_void = std::ptr::null_mut();
            let o_bytes_len = std::mem::size_of_val(out);
            if (st.fns.vk_map_memory)(
                st.device,
                st.buf_y.mem,
                0,
                o_bytes_len as u64,
                0,
                &mut mapped,
            ) != VK_SUCCESS
            {
                return Err(ComputeError::InvalidConfig(
                    "vkMapMemory flash_attn readback failed",
                ));
            }
            std::ptr::copy_nonoverlapping(mapped as *const f32, out.as_mut_ptr(), out.len());
            (st.fns.vk_unmap_memory)(st.device, st.buf_y.mem);
            Ok(())
        }
    }
}

fn vk_weight_fingerprint(bytes: &[u8]) -> u128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15 ^ (bytes.len() as u64).rotate_left(17);
    let stride = (bytes.len() / 64).max(1);
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i] as u64;
        h1 ^= b;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= b.wrapping_add(i as u64);
        h2 = h2.wrapping_mul(0x517c_c1b7_2722_0a95);
        i = i.saturating_add(stride);
    }
    if let Some(&last) = bytes.last() {
        h1 ^= last as u64;
        h2 ^= (last as u64).rotate_left(8);
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

unsafe fn find_host_visible_mem_type(
    mem_props: &VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    let want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    (0..mem_props.memory_type_count.min(32)).find(|&i| {
        (type_bits & (1u32 << i)) != 0
            && (mem_props.memory_types[i as usize].property_flags & want) == want
    })
}

unsafe fn find_device_local_mem_type(
    mem_props: &VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    // Prefer pure DEVICE_LOCAL VRAM on discrete GPUs, then any DEVICE_LOCAL type.
    (0..mem_props.memory_type_count.min(32))
        .find(|&i| {
            let flags = mem_props.memory_types[i as usize].property_flags;
            (type_bits & (1u32 << i)) != 0
                && (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
                && (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0
        })
        .or_else(|| {
            (0..mem_props.memory_type_count.min(32)).find(|&i| {
                let flags = mem_props.memory_types[i as usize].property_flags;
                (type_bits & (1u32 << i)) != 0
                    && (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
            })
        })
}

unsafe fn alloc_device_local_vk_buf(
    fns: &VkComputeFns,
    device: VkDevice,
    mem_props: &VkPhysicalDeviceMemoryProperties,
    min_bytes: usize,
) -> Result<VkBufferAlloc> {
    let alloc_cap = min_bytes.next_multiple_of(4096);
    let bci = VkBufferCreateInfo {
        s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        size: alloc_cap as u64,
        usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sharing_mode: 0,
        queue_family_index_count: 0,
        p_queue_family_indices: std::ptr::null(),
    };
    let mut buf: VkBuffer = 0;
    if unsafe { (fns.vk_create_buffer)(device, &bci, std::ptr::null(), &mut buf) } != VK_SUCCESS {
        return Err(ComputeError::InvalidConfig("vkCreateBuffer DEVICE_LOCAL failed"));
    }
    let mut reqs = VkMemoryRequirements::default();
    unsafe {
        (fns.vk_get_buffer_mem_reqs)(device, buf, &mut reqs);
    }
    let Some(mem_idx) = (unsafe { find_device_local_mem_type(mem_props, reqs.memory_type_bits) })
    else {
        unsafe {
            (fns.vk_destroy_buffer)(device, buf, std::ptr::null());
        }
        return Err(ComputeError::InvalidConfig(
            "no DEVICE_LOCAL Vulkan memory type",
        ));
    };
    let mai = VkMemoryAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        p_next: std::ptr::null(),
        allocation_size: reqs.size,
        memory_type_index: mem_idx,
    };
    let mut mem: VkDeviceMemory = 0;
    if unsafe { (fns.vk_allocate_memory)(device, &mai, std::ptr::null(), &mut mem) } != VK_SUCCESS {
        unsafe {
            (fns.vk_destroy_buffer)(device, buf, std::ptr::null());
        }
        return Err(ComputeError::InvalidConfig("vkAllocateMemory DEVICE_LOCAL failed"));
    }
    if unsafe { (fns.vk_bind_buffer_memory)(device, buf, mem, 0) } != VK_SUCCESS {
        unsafe {
            (fns.vk_free_memory)(device, mem, std::ptr::null());
            (fns.vk_destroy_buffer)(device, buf, std::ptr::null());
        }
        return Err(ComputeError::InvalidConfig("vkBindBufferMemory DEVICE_LOCAL failed"));
    }
    Ok(VkBufferAlloc {
        buf,
        mem,
        cap: alloc_cap,
    })
}

unsafe fn copy_vk_buf_sync(
    fns: &VkComputeFns,
    queue: VkQueue,
    cmd_buf: VkCommandBuffer,
    src: VkBuffer,
    dst: VkBuffer,
    size: u64,
) -> Result<()> {
    let Some(cmd_copy) = fns.vk_cmd_copy_buffer else {
        return Err(ComputeError::InvalidConfig("vkCmdCopyBuffer unavailable"));
    };
    let begin_info = VkCommandBufferBeginInfo {
        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        p_next: std::ptr::null(),
        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        p_inheritance_info: std::ptr::null(),
    };
    unsafe {
        if (fns.vk_begin_command_buffer)(cmd_buf, &begin_info) != VK_SUCCESS {
            return Err(ComputeError::InvalidConfig("vkBeginCommandBuffer copy failed"));
        }
        let region = VkBufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size,
        };
        cmd_copy(cmd_buf, src, dst, 1, &region);
        if (fns.vk_end_command_buffer)(cmd_buf) != VK_SUCCESS {
            return Err(ComputeError::InvalidConfig("vkEndCommandBuffer copy failed"));
        }
        let submit_info = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: std::ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: std::ptr::null(),
            p_wait_dst_stage_mask: std::ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd_buf,
            signal_semaphore_count: 0,
            p_signal_semaphores: std::ptr::null(),
        };
        if (fns.vk_queue_submit)(queue, 1, &submit_info, 0) != VK_SUCCESS
            || (fns.vk_queue_wait_idle)(queue) != VK_SUCCESS
        {
            return Err(ComputeError::InvalidConfig("Vulkan copy queue submit failed"));
        }
    }
    Ok(())
}

unsafe fn ensure_vk_buf(
    fns: &VkComputeFns,
    device: VkDevice,
    mem_props: &VkPhysicalDeviceMemoryProperties,
    slot: &mut VkBufferAlloc,
    min_bytes: usize,
    usage: u32,
) -> Result<bool> {
    if slot.buf != 0 && slot.cap >= min_bytes {
        return Ok(false);
    }
    if slot.buf != 0 {
        unsafe {
            (fns.vk_destroy_buffer)(device, slot.buf, std::ptr::null());
        }
        slot.buf = 0;
    }
    if slot.mem != 0 {
        unsafe {
            (fns.vk_free_memory)(device, slot.mem, std::ptr::null());
        }
        slot.mem = 0;
    }
    let alloc_cap = min_bytes.next_multiple_of(4096);
    let bci = VkBufferCreateInfo {
        s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        size: alloc_cap as u64,
        usage,
        sharing_mode: 0,
        queue_family_index_count: 0,
        p_queue_family_indices: std::ptr::null(),
    };
    let mut buf: VkBuffer = 0;
    if unsafe { (fns.vk_create_buffer)(device, &bci, std::ptr::null(), &mut buf) } != VK_SUCCESS {
        return Err(ComputeError::InvalidConfig("vkCreateBuffer failed"));
    }
    let mut reqs = VkMemoryRequirements::default();
    unsafe {
        (fns.vk_get_buffer_mem_reqs)(device, buf, &mut reqs);
    }
    let Some(mem_idx) = (unsafe { find_host_visible_mem_type(mem_props, reqs.memory_type_bits) })
    else {
        unsafe {
            (fns.vk_destroy_buffer)(device, buf, std::ptr::null());
        }
        return Err(ComputeError::InvalidConfig(
            "no host-visible coherent Vulkan memory type",
        ));
    };
    let mai = VkMemoryAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        p_next: std::ptr::null(),
        allocation_size: reqs.size,
        memory_type_index: mem_idx,
    };
    let mut mem: VkDeviceMemory = 0;
    if unsafe { (fns.vk_allocate_memory)(device, &mai, std::ptr::null(), &mut mem) } != VK_SUCCESS {
        unsafe {
            (fns.vk_destroy_buffer)(device, buf, std::ptr::null());
        }
        return Err(ComputeError::InvalidConfig("vkAllocateMemory failed"));
    }
    if unsafe { (fns.vk_bind_buffer_memory)(device, buf, mem, 0) } != VK_SUCCESS {
        unsafe {
            (fns.vk_free_memory)(device, mem, std::ptr::null());
            (fns.vk_destroy_buffer)(device, buf, std::ptr::null());
        }
        return Err(ComputeError::InvalidConfig("vkBindBufferMemory failed"));
    }
    slot.buf = buf;
    slot.mem = mem;
    slot.cap = alloc_cap;
    Ok(true)
}

unsafe fn upload_vk_buf(
    fns: &VkComputeFns,
    device: VkDevice,
    slot: &VkBufferAlloc,
    data: &[u8],
) -> Result<()> {
    let mut mapped: *mut c_void = std::ptr::null_mut();
    if unsafe {
        (fns.vk_map_memory)(device, slot.mem, 0, data.len().max(16) as u64, 0, &mut mapped)
    } != VK_SUCCESS
    {
        return Err(ComputeError::InvalidConfig("vkMapMemory upload failed"));
    }
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), mapped as *mut u8, data.len());
        (fns.vk_unmap_memory)(device, slot.mem);
    }
    Ok(())
}

unsafe fn init_vulkan_compute(
    lib: *mut c_void,
    instance: VkInstance,
    phys_dev: VkPhysicalDevice,
    mem_props: VkPhysicalDeviceMemoryProperties,
    device_local_vram_bytes: u64,
    queue_family: u32,
    vk_destroy_instance: unsafe extern "C" fn(VkInstance, *const c_void),
) -> Option<VkComputeState> {
    unsafe {
        let vk_create_device: unsafe extern "C" fn(
            VkPhysicalDevice,
            *const VkDeviceCreateInfo,
            *const c_void,
            *mut VkDevice,
        ) -> VkResult = std::mem::transmute(get_symbol(lib, b"vkCreateDevice\0")?);
        let vk_destroy_device: unsafe extern "C" fn(VkDevice, *const c_void) =
            std::mem::transmute(get_symbol(lib, b"vkDestroyDevice\0")?);
        let vk_get_device_queue: unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue) =
            std::mem::transmute(get_symbol(lib, b"vkGetDeviceQueue\0")?);
        let vk_create_shader_module: unsafe extern "C" fn(
            VkDevice,
            *const VkShaderModuleCreateInfo,
            *const c_void,
            *mut VkShaderModule,
        ) -> VkResult = std::mem::transmute(get_symbol(lib, b"vkCreateShaderModule\0")?);
        let vk_destroy_shader_module: unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void) =
            std::mem::transmute(get_symbol(lib, b"vkDestroyShaderModule\0")?);
        let vk_create_ds_layout: unsafe extern "C" fn(
            VkDevice,
            *const VkDescriptorSetLayoutCreateInfo,
            *const c_void,
            *mut VkDescriptorSetLayout,
        ) -> VkResult = std::mem::transmute(get_symbol(lib, b"vkCreateDescriptorSetLayout\0")?);
        let vk_destroy_descriptor_set_layout: unsafe extern "C" fn(
            VkDevice,
            VkDescriptorSetLayout,
            *const c_void,
        ) = std::mem::transmute(get_symbol(lib, b"vkDestroyDescriptorSetLayout\0")?);
        let vk_create_pipe_layout: unsafe extern "C" fn(
            VkDevice,
            *const VkPipelineLayoutCreateInfo,
            *const c_void,
            *mut VkPipelineLayout,
        ) -> VkResult = std::mem::transmute(get_symbol(lib, b"vkCreatePipelineLayout\0")?);
        let vk_destroy_pipeline_layout: unsafe extern "C" fn(
            VkDevice,
            VkPipelineLayout,
            *const c_void,
        ) = std::mem::transmute(get_symbol(lib, b"vkDestroyPipelineLayout\0")?);
        let vk_create_compute_pipes: unsafe extern "C" fn(
            VkDevice,
            VkPipelineCache,
            u32,
            *const VkComputePipelineCreateInfo,
            *const c_void,
            *mut VkPipeline,
        ) -> VkResult = std::mem::transmute(get_symbol(lib, b"vkCreateComputePipelines\0")?);
        let vk_destroy_pipeline: unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void) =
            std::mem::transmute(get_symbol(lib, b"vkDestroyPipeline\0")?);
        let vk_create_desc_pool: unsafe extern "C" fn(
            VkDevice,
            *const VkDescriptorPoolCreateInfo,
            *const c_void,
            *mut VkDescriptorPool,
        ) -> VkResult = std::mem::transmute(get_symbol(lib, b"vkCreateDescriptorPool\0")?);
        let vk_destroy_descriptor_pool: unsafe extern "C" fn(
            VkDevice,
            VkDescriptorPool,
            *const c_void,
        ) = std::mem::transmute(get_symbol(lib, b"vkDestroyDescriptorPool\0")?);
        let vk_alloc_desc_sets: unsafe extern "C" fn(
            VkDevice,
            *const VkDescriptorSetAllocateInfo,
            *mut VkDescriptorSet,
        ) -> VkResult = std::mem::transmute(get_symbol(lib, b"vkAllocateDescriptorSets\0")?);
        let vk_create_cmd_pool: unsafe extern "C" fn(
            VkDevice,
            *const VkCommandPoolCreateInfo,
            *const c_void,
            *mut VkCommandPool,
        ) -> VkResult = std::mem::transmute(get_symbol(lib, b"vkCreateCommandPool\0")?);
        let vk_destroy_command_pool: unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void) =
            std::mem::transmute(get_symbol(lib, b"vkDestroyCommandPool\0")?);
        let vk_alloc_cmd_bufs: unsafe extern "C" fn(
            VkDevice,
            *const VkCommandBufferAllocateInfo,
            *mut VkCommandBuffer,
        ) -> VkResult = std::mem::transmute(get_symbol(lib, b"vkAllocateCommandBuffers\0")?);

        let fns = VkComputeFns {
            vk_destroy_instance,
            vk_destroy_device,
            vk_create_buffer: std::mem::transmute(get_symbol(lib, b"vkCreateBuffer\0")?),
            vk_destroy_buffer: std::mem::transmute(get_symbol(lib, b"vkDestroyBuffer\0")?),
            vk_get_buffer_mem_reqs: std::mem::transmute(get_symbol(
                lib,
                b"vkGetBufferMemoryRequirements\0",
            )?),
            vk_allocate_memory: std::mem::transmute(get_symbol(lib, b"vkAllocateMemory\0")?),
            vk_free_memory: std::mem::transmute(get_symbol(lib, b"vkFreeMemory\0")?),
            vk_bind_buffer_memory: std::mem::transmute(get_symbol(lib, b"vkBindBufferMemory\0")?),
            vk_map_memory: std::mem::transmute(get_symbol(lib, b"vkMapMemory\0")?),
            vk_unmap_memory: std::mem::transmute(get_symbol(lib, b"vkUnmapMemory\0")?),
            vk_update_descriptor_sets: std::mem::transmute(get_symbol(
                lib,
                b"vkUpdateDescriptorSets\0",
            )?),
            vk_begin_command_buffer: std::mem::transmute(get_symbol(
                lib,
                b"vkBeginCommandBuffer\0",
            )?),
            vk_end_command_buffer: std::mem::transmute(get_symbol(lib, b"vkEndCommandBuffer\0")?),
            vk_cmd_bind_pipeline: std::mem::transmute(get_symbol(lib, b"vkCmdBindPipeline\0")?),
            vk_cmd_bind_descriptor_sets: std::mem::transmute(get_symbol(
                lib,
                b"vkCmdBindDescriptorSets\0",
            )?),
            vk_cmd_dispatch: std::mem::transmute(get_symbol(lib, b"vkCmdDispatch\0")?),
            vk_cmd_copy_buffer: get_symbol(lib, b"vkCmdCopyBuffer\0")
                .map(|p| std::mem::transmute(p)),
            vk_queue_submit: std::mem::transmute(get_symbol(lib, b"vkQueueSubmit\0")?),
            vk_queue_wait_idle: std::mem::transmute(get_symbol(lib, b"vkQueueWaitIdle\0")?),
            vk_destroy_pipeline,
            vk_destroy_pipeline_layout,
            vk_destroy_descriptor_set_layout,
            vk_destroy_descriptor_pool,
            vk_destroy_command_pool,
        };

        let prio = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            queue_family_index: queue_family,
            queue_count: 1,
            p_queue_priorities: &prio,
        };
        let dci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &qci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: std::ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: std::ptr::null(),
            p_enabled_features: std::ptr::null(),
        };
        let mut device: VkDevice = std::ptr::null_mut();
        if vk_create_device(phys_dev, &dci, std::ptr::null(), &mut device) != VK_SUCCESS
            || device.is_null()
        {
            return None;
        }
        let mut queue: VkQueue = std::ptr::null_mut();
        vk_get_device_queue(device, queue_family, 0, &mut queue);

        let bindings: [VkDescriptorSetLayoutBinding; 4] = std::array::from_fn(|i| {
            VkDescriptorSetLayoutBinding {
                binding: i as u32,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: std::ptr::null(),
            }
        });
        let dslci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            binding_count: 4,
            p_bindings: bindings.as_ptr(),
        };
        let mut ds_layout: VkDescriptorSetLayout = 0;
        if vk_create_ds_layout(device, &dslci, std::ptr::null(), &mut ds_layout) != VK_SUCCESS {
            vk_destroy_device(device, std::ptr::null());
            return None;
        }

        let plci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &ds_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: std::ptr::null(),
        };
        let mut pipe_layout: VkPipelineLayout = 0;
        if vk_create_pipe_layout(device, &plci, std::ptr::null(), &mut pipe_layout) != VK_SUCCESS {
            vk_destroy_descriptor_set_layout(device, ds_layout, std::ptr::null());
            vk_destroy_device(device, std::ptr::null());
            return None;
        }

        let create_pipe = |spv: &[u32]| -> Option<VkPipeline> {
            let smci = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                code_size: std::mem::size_of_val(spv),
                p_code: spv.as_ptr(),
            };
            let mut sm: VkShaderModule = 0;
            if vk_create_shader_module(device, &smci, std::ptr::null(), &mut sm) != VK_SUCCESS {
                return None;
            }
            let cpci = VkComputePipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    p_next: std::ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module: sm,
                    p_name: b"main\0".as_ptr(),
                    p_specialization_info: std::ptr::null(),
                },
                layout: pipe_layout,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
            };
            let mut pipe: VkPipeline = 0;
            let rc = vk_create_compute_pipes(device, 0, 1, &cpci, std::ptr::null(), &mut pipe);
            vk_destroy_shader_module(device, sm, std::ptr::null());
            if rc == VK_SUCCESS && pipe != 0 {
                Some(pipe)
            } else {
                None
            }
        };

        let spvs = [
            build_spirv_matvec_f32(),
            build_spirv_matvec_f16(),
            build_spirv_matvec_q8_0(),
            build_spirv_matvec_q4_0(),
            build_spirv_matvec_q5_0(),
            build_spirv_matvec_q5_1(),
            build_spirv_matvec_q2_k(),
            build_spirv_matvec_q3_k(),
            build_spirv_matvec_q4_k(),
            build_spirv_matvec_q5_k(),
            build_spirv_matvec_q6_k(),
            build_spirv_matvec_iq4_nl(),
            build_spirv_matvec_iq4_xs(),
            build_spirv_flash_attn_f32(),
            build_spirv_flash_attn_f16(),
        ];
        let mut pipes = [0u64; 15];
        let destroy_pipes = |created: &[VkPipeline]| {
            for &p in created {
                if p != 0 {
                    vk_destroy_pipeline(device, p, std::ptr::null());
                }
            }
        };
        for (idx, spv) in spvs.iter().enumerate() {
            match create_pipe(spv) {
                Some(p) => pipes[idx] = p,
                None => {
                    destroy_pipes(&pipes[..idx]);
                    vk_destroy_pipeline_layout(device, pipe_layout, std::ptr::null());
                    vk_destroy_descriptor_set_layout(device, ds_layout, std::ptr::null());
                    vk_destroy_device(device, std::ptr::null());
                    return None;
                }
            }
        }
        let [
            pipe_f32,
            pipe_f16,
            pipe_q8_0,
            pipe_q4_0,
            pipe_q5_0,
            pipe_q5_1,
            pipe_q2_k,
            pipe_q3_k,
            pipe_q4_k,
            pipe_q5_k,
            pipe_q6_k,
            pipe_iq4_nl,
            pipe_iq4_xs,
            pipe_flash_attn_f32,
            pipe_flash_attn_f16,
        ] = pipes;

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 4,
        };
        let dpci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        let mut desc_pool: VkDescriptorPool = 0;
        if vk_create_desc_pool(device, &dpci, std::ptr::null(), &mut desc_pool) != VK_SUCCESS {
            destroy_pipes(&pipes);
            vk_destroy_pipeline_layout(device, pipe_layout, std::ptr::null());
            vk_destroy_descriptor_set_layout(device, ds_layout, std::ptr::null());
            vk_destroy_device(device, std::ptr::null());
            return None;
        }
        let dsai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &ds_layout,
        };
        let mut desc_set: VkDescriptorSet = 0;
        if vk_alloc_desc_sets(device, &dsai, &mut desc_set) != VK_SUCCESS {
            vk_destroy_descriptor_pool(device, desc_pool, std::ptr::null());
            destroy_pipes(&pipes);
            vk_destroy_pipeline_layout(device, pipe_layout, std::ptr::null());
            vk_destroy_descriptor_set_layout(device, ds_layout, std::ptr::null());
            vk_destroy_device(device, std::ptr::null());
            return None;
        }

        let cpci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: queue_family,
        };
        let mut cmd_pool: VkCommandPool = std::ptr::null_mut();
        if vk_create_cmd_pool(device, &cpci, std::ptr::null(), &mut cmd_pool) != VK_SUCCESS {
            vk_destroy_descriptor_pool(device, desc_pool, std::ptr::null());
            destroy_pipes(&pipes);
            vk_destroy_pipeline_layout(device, pipe_layout, std::ptr::null());
            vk_destroy_descriptor_set_layout(device, ds_layout, std::ptr::null());
            vk_destroy_device(device, std::ptr::null());
            return None;
        }
        let cbai = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: std::ptr::null(),
            command_pool: cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut cmd_buf: VkCommandBuffer = std::ptr::null_mut();
        if vk_alloc_cmd_bufs(device, &cbai, &mut cmd_buf) != VK_SUCCESS {
            vk_destroy_command_pool(device, cmd_pool, std::ptr::null());
            vk_destroy_descriptor_pool(device, desc_pool, std::ptr::null());
            destroy_pipes(&pipes);
            vk_destroy_pipeline_layout(device, pipe_layout, std::ptr::null());
            vk_destroy_descriptor_set_layout(device, ds_layout, std::ptr::null());
            vk_destroy_device(device, std::ptr::null());
            return None;
        }

        let weight_cache_budget = ((device_local_vram_bytes / 2) as usize)
            .clamp(64 * 1024 * 1024, 2 * 1024 * 1024 * 1024);

        Some(VkComputeState {
            instance,
            device,
            queue,
            cmd_pool,
            cmd_buf,
            ds_layout,
            pipe_layout,
            desc_pool,
            desc_set,
            pipe_f32,
            pipe_f16,
            pipe_q8_0,
            pipe_q4_0,
            pipe_q5_0,
            pipe_q5_1,
            pipe_q2_k,
            pipe_q3_k,
            pipe_q4_k,
            pipe_q5_k,
            pipe_q6_k,
            pipe_iq4_nl,
            pipe_iq4_xs,
            pipe_flash_attn_f32,
            pipe_flash_attn_f16,
            mem_props,
            buf_w: VkBufferAlloc::default(),
            buf_x: VkBufferAlloc::default(),
            buf_y: VkBufferAlloc::default(),
            buf_p: VkBufferAlloc::default(),
            weight_cache: HashMap::new(),
            weight_cache_bytes: 0,
            weight_cache_budget,
            weight_cache_hits: 0,
            weight_cache_misses: 0,
            bound_w_buf: 0,
            fns,
        })
    }
}

#[cfg(target_os = "windows")]
unsafe fn load_vulkan_library() -> Option<*mut c_void> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
    }
    let h = unsafe { LoadLibraryA(b"vulkan-1.dll\0".as_ptr()) };
    if h.is_null() { None } else { Some(h) }
}

#[cfg(target_os = "windows")]
unsafe fn get_symbol(lib: *mut c_void, name_nul: &[u8]) -> Option<*mut c_void> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    }
    let p = unsafe { GetProcAddress(lib, name_nul.as_ptr()) };
    if p.is_null() { None } else { Some(p) }
}

#[cfg(target_os = "linux")]
unsafe fn load_vulkan_library() -> Option<*mut c_void> {
    const RTLD_NOW: i32 = 2;
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
    }
    let h = unsafe { dlopen(b"libvulkan.so.1\0".as_ptr(), RTLD_NOW) };
    if !h.is_null() {
        return Some(h);
    }
    let h2 = unsafe { dlopen(b"libvulkan.so\0".as_ptr(), RTLD_NOW) };
    if h2.is_null() { None } else { Some(h2) }
}

#[cfg(target_os = "macos")]
unsafe fn load_vulkan_library() -> Option<*mut c_void> {
    const RTLD_NOW: i32 = 2;
    unsafe extern "C" {
        fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
    }
    let h = unsafe { dlopen(b"libMoltenVK.dylib\0".as_ptr(), RTLD_NOW) };
    if !h.is_null() {
        return Some(h);
    }
    let h2 = unsafe { dlopen(b"libvulkan.1.dylib\0".as_ptr(), RTLD_NOW) };
    if h2.is_null() { None } else { Some(h2) }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
unsafe fn get_symbol(lib: *mut c_void, name_nul: &[u8]) -> Option<*mut c_void> {
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
    }
    let p = unsafe { dlsym(lib, name_nul.as_ptr()) };
    if p.is_null() { None } else { Some(p) }
}

#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
unsafe fn load_vulkan_library() -> Option<*mut c_void> {
    None
}

#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
unsafe fn get_symbol(_lib: *mut c_void, _name_nul: &[u8]) -> Option<*mut c_void> {
    None
}
