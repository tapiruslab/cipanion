//! Zero-dependency dynamic Vulkan Compute loader (`vulkan-1.dll` / `libvulkan.so.1` / `libMoltenVK.dylib`).
//!
//! Discovers Vulkan-capable GPUs (AMD Radeon, Intel Arc/Iris, NVIDIA, Apple MoltenVK, Qualcomm Adreno),
//! enumerates device-local VRAM heaps, and locates compute queue families at runtime without any
//! external crate dependencies or Vulkan SDK required at build time.

#![allow(clippy::manual_c_str_literals)]

use std::ffi::c_void;

type VkResult = i32;
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;

const VK_SUCCESS: VkResult = 0;
const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;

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

/// Live Vulkan Compute runtime probe supporting AMD, Intel, NVIDIA, and Apple MoltenVK.
pub struct VulkanAccelerator {
    devices: Vec<VulkanDeviceInfo>,
}

impl VulkanAccelerator {
    /// Dynamically loads the OS Vulkan ICD loader (`vulkan-1.dll` / `libvulkan.so.1` / `libMoltenVK.dylib`)
    /// and enumerates all compute-capable physical GPUs.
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

                // Sum device-local heap sizes referenced by device-local memory types.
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
            }

            vk_destroy_instance(instance, std::ptr::null());
            if devices.is_empty() {
                None
            } else {
                Some(Self { devices })
            }
        }
    }

    /// All discovered Vulkan compute-capable devices.
    #[inline]
    pub fn devices(&self) -> &[VulkanDeviceInfo] {
        &self.devices
    }

    /// Primary discrete or highest-VRAM Vulkan compute device.
    pub fn primary_device(&self) -> Option<&VulkanDeviceInfo> {
        self.devices
            .iter()
            .max_by_key(|d| (d.device_type == 2, d.device_local_vram_bytes))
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
