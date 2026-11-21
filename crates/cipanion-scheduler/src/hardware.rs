use std::fmt;
use std::process::Command;

/// GPU hardware vendor classification used for backend selection and memory heuristics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Unknown,
}

impl GpuVendor {
    pub fn from_name(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("nvidia")
            || lower.contains("geforce")
            || lower.contains("rtx")
            || lower.contains("gtx")
            || lower.contains("quadro")
            || lower.contains("tesla")
        {
            Self::Nvidia
        } else if lower.contains("amd") || lower.contains("radeon") || lower.contains("instinct") {
            Self::Amd
        } else if lower.contains("intel")
            || lower.contains("arc")
            || lower.contains("iris")
            || lower.contains("uhd")
        {
            Self::Intel
        } else if lower.contains("apple") {
            Self::Apple
        } else {
            Self::Unknown
        }
    }
}

impl fmt::Display for GpuVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvidia => f.write_str("NVIDIA"),
            Self::Amd => f.write_str("AMD"),
            Self::Intel => f.write_str("Intel"),
            Self::Apple => f.write_str("Apple"),
            Self::Unknown => f.write_str("Unknown"),
        }
    }
}

/// Detected GPU adapter and memory budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: String,
    pub vendor: GpuVendor,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    /// True for Apple Silicon or APU unified memory pools where GPU and CPU share system RAM.
    pub unified_memory: bool,
}

/// Auto-profiled host hardware capabilities used by the 3-tier memory scheduler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareProfile {
    pub cpu_cores: usize,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub gpus: Vec<GpuInfo>,
    pub detected_via: String,
}

impl HardwareProfile {
    /// Constructs an explicit hardware profile (useful for simulation, CLI overrides, and tests).
    pub fn custom(
        cpu_cores: usize,
        ram_total_bytes: u64,
        ram_available_bytes: u64,
        gpus: Vec<GpuInfo>,
    ) -> Self {
        Self {
            cpu_cores: cpu_cores.max(1),
            ram_total_bytes,
            ram_available_bytes: ram_available_bytes.min(ram_total_bytes),
            gpus,
            detected_via: "custom".to_owned(),
        }
    }

    /// Auto-detects host CPU cores, system RAM, and GPU/VRAM without external runtime dependencies.
    pub fn detect() -> Self {
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        let (ram_total_bytes, ram_available_bytes, ram_src) = detect_system_memory();
        let (gpus, gpu_src) = detect_gpus(ram_total_bytes, ram_available_bytes);

        Self {
            cpu_cores,
            ram_total_bytes,
            ram_available_bytes,
            gpus,
            detected_via: format!("ram:{ram_src}, gpu:{gpu_src}"),
        }
    }

    /// Returns the primary GPU adapter (largest VRAM pool), if any.
    pub fn primary_gpu(&self) -> Option<&GpuInfo> {
        self.gpus.iter().max_by_key(|g| g.vram_total_bytes)
    }

    /// True if the primary GPU uses unified memory shared with host RAM.
    pub fn is_unified_memory(&self) -> bool {
        self.primary_gpu().is_some_and(|g| g.unified_memory)
    }

    /// Total VRAM bytes reported across all detected GPUs.
    pub fn total_vram_bytes(&self) -> u64 {
        self.gpus
            .iter()
            .map(|g| g.vram_total_bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Free VRAM bytes reported across all detected GPUs.
    pub fn free_vram_bytes(&self) -> u64 {
        self.gpus
            .iter()
            .map(|g| g.vram_free_bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Computes usable VRAM after reserving `headroom_ratio` (clamped to `[0.0, 0.9]`).
    pub fn usable_vram_bytes(&self, headroom_ratio: f64) -> u64 {
        let ratio = headroom_ratio.clamp(0.0, 0.9);
        let base = if self.free_vram_bytes() > 0 {
            self.free_vram_bytes()
        } else {
            self.total_vram_bytes()
        };
        ((base as f64) * (1.0 - ratio)) as u64
    }

    /// Computes usable host RAM after reserving `headroom_ratio` (clamped to `[0.0, 0.9]`).
    pub fn usable_ram_bytes(&self, headroom_ratio: f64) -> u64 {
        let ratio = headroom_ratio.clamp(0.0, 0.9);
        let base = if self.ram_available_bytes > 0 {
            self.ram_available_bytes
        } else {
            self.ram_total_bytes
        };
        ((base as f64) * (1.0 - ratio)) as u64
    }
}

fn detect_system_memory() -> (u64, u64, &'static str) {
    #[cfg(target_os = "windows")]
    {
        if let Some((total, avail)) = windows_memory_status() {
            return (total, avail, "win32-GlobalMemoryStatusEx");
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Some((total, avail)) = linux_proc_meminfo() {
            return (total, avail, "linux-proc-meminfo");
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Some((total, avail)) = macos_sysctl_memory() {
            return (total, avail, "macos-sysctl");
        }
    }

    // Conservative fallback when OS memory query is unavailable.
    let fallback_total = 8u64 * 1024 * 1024 * 1024;
    let fallback_avail = 4u64 * 1024 * 1024 * 1024;
    (fallback_total, fallback_avail, "fallback")
}

#[cfg(target_os = "windows")]
fn windows_memory_status() -> Option<(u64, u64)> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };

    // SAFETY: `status` is properly initialized with its exact byte size in `dw_length`.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 && status.ull_total_phys > 0 {
        Some((status.ull_total_phys, status.ull_avail_phys))
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
fn linux_proc_meminfo() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kib: Option<u64> = None;
    let mut avail_kib: Option<u64> = None;
    let mut free_kib: Option<u64> = None;

    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = parse_leading_u64(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = parse_leading_u64(rest);
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            free_kib = parse_leading_u64(rest);
        }
    }

    let total = total_kib?.saturating_mul(1024);
    let avail = avail_kib.or(free_kib).unwrap_or(0).saturating_mul(1024);
    Some((total, avail))
}

#[cfg(target_os = "macos")]
fn macos_sysctl_memory() -> Option<(u64, u64)> {
    let out = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let total = std::str::from_utf8(&out.stdout)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()?;
    // Conservative 75% available estimate without spawning vm_stat.
    let avail = (total as f64 * 0.75) as u64;
    Some((total, avail))
}

#[cfg(target_os = "linux")]
fn parse_leading_u64(s: &str) -> Option<u64> {
    s.split_whitespace().next()?.parse::<u64>().ok()
}

fn detect_gpus(ram_total_bytes: u64, ram_available_bytes: u64) -> (Vec<GpuInfo>, &'static str) {
    if let Some(gpus) = probe_nvidia_smi()
        && !gpus.is_empty()
    {
        return (gpus, "nvidia-smi");
    }

    #[cfg(target_os = "macos")]
    {
        if let Some(gpu) = probe_apple_silicon(ram_total_bytes, ram_available_bytes) {
            return (vec![gpu], "macos-apple-unified");
        }
    }

    #[cfg(target_os = "windows")]
    {
        let _ = (ram_total_bytes, ram_available_bytes);
        if let Some(gpus) = probe_windows_video_controllers()
            && !gpus.is_empty()
        {
            return (gpus, "windows-cim");
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = (ram_total_bytes, ram_available_bytes);
    }

    (Vec::new(), "none")
}

fn probe_nvidia_smi() -> Option<Vec<GpuInfo>> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = std::str::from_utf8(&output.stdout).ok()?;
    let mut gpus = Vec::new();

    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 3 {
            continue;
        }
        let name = parts[0].to_owned();
        let total_mib = parts[1].parse::<u64>().ok()?;
        let free_mib = parts[2].parse::<u64>().ok().unwrap_or(total_mib);
        gpus.push(GpuInfo {
            vendor: GpuVendor::from_name(&name),
            name,
            vram_total_bytes: total_mib.saturating_mul(1024 * 1024),
            vram_free_bytes: free_mib.saturating_mul(1024 * 1024),
            unified_memory: false,
        });
    }

    Some(gpus)
}

#[cfg(target_os = "macos")]
fn probe_apple_silicon(ram_total_bytes: u64, ram_available_bytes: u64) -> Option<GpuInfo> {
    let out = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let brand = std::str::from_utf8(&out.stdout).ok()?.trim().to_owned();
    if !brand.to_ascii_lowercase().contains("apple") {
        return None;
    }
    // macOS Metal typically allows up to ~75% of unified RAM to be wired for GPU compute.
    let metal_max = (ram_total_bytes as f64 * 0.75) as u64;
    let metal_free = ram_available_bytes.min(metal_max);
    Some(GpuInfo {
        name: format!("{brand} Unified GPU"),
        vendor: GpuVendor::Apple,
        vram_total_bytes: metal_max,
        vram_free_bytes: metal_free,
        unified_memory: true,
    })
}

#[cfg(target_os = "windows")]
fn probe_windows_video_controllers() -> Option<Vec<GpuInfo>> {
    // Query AdapterRAM via CIM; skip Microsoft Basic Display Adapter or 0-byte adapters.
    let output = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }",
        ])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = std::str::from_utf8(&output.stdout).ok()?;
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let Some((name_raw, ram_raw)) = line.split_once('|') else {
            continue;
        };
        let name = name_raw.trim();
        if name.is_empty() || name.to_ascii_lowercase().contains("microsoft basic") {
            continue;
        }
        let Ok(vram) = ram_raw.trim().parse::<u64>() else {
            continue;
        };
        if vram == 0 {
            continue;
        }
        let vendor = GpuVendor::from_name(name);
        let unified_memory = vendor == GpuVendor::Intel
            && (name.to_ascii_lowercase().contains("uhd")
                || name.to_ascii_lowercase().contains("iris"));
        gpus.push(GpuInfo {
            name: name.to_owned(),
            vendor,
            vram_total_bytes: vram,
            // Win32_VideoController reports adapter capacity rather than free VRAM.
            vram_free_bytes: (vram as f64 * 0.85) as u64,
            unified_memory,
        });
    }

    Some(gpus)
}
