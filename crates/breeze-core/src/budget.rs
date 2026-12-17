//! Pure memory-admission decisions for the host profiles.

use core::error::Error;
use core::fmt;

/// One binary mebibyte.
pub const MIB: u64 = 1024 * 1024;
/// One binary gibibyte.
pub const GIB: u64 = 1024 * MIB;
/// Minimum process headroom reserved by the runtime formula.
pub const MINIMUM_HEADROOM_BYTES: u64 = 512 * MIB;
/// Extra allowance over the measured empty-process peak.
pub const HEADROOM_ALLOWANCE_BYTES: u64 = 256 * MIB;

/// A checked unsigned byte count.
#[derive(Debug, PartialEq, Eq)]
pub struct Bytes(u64);

impl Bytes {
    /// Zero bytes.
    pub const ZERO: Self = Self(0);

    /// Construct from bytes.
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Construct from binary gibibytes.
    pub fn gib(count: u64) -> Self {
        match count.checked_mul(GIB) {
            Some(bytes) => Self(bytes),
            None => panic!("GiB value does not fit in u64 bytes"),
        }
    }

    /// Construct from binary mebibytes.
    pub fn mib(count: u64) -> Self {
        match count.checked_mul(MIB) {
            Some(bytes) => Self(bytes),
            None => panic!("MiB value does not fit in u64 bytes"),
        }
    }

    /// Raw byte count.
    pub const fn as_u64(&self) -> u64 {
        self.0
    }

    /// Checked addition.
    pub fn checked_add(self, other: Self) -> Option<Self> {
        self.0.checked_add(other.0).map(Self)
    }

    /// Checked subtraction.
    pub fn checked_sub(self, other: Self) -> Option<Self> {
        self.0.checked_sub(other.0).map(Self)
    }

    /// Smaller byte count.
    pub fn min(self, other: Self) -> Self {
        if self.0 <= other.0 { self } else { other }
    }

    /// Larger byte count.
    pub fn max(self, other: Self) -> Self {
        if self.0 >= other.0 { self } else { other }
    }
}

impl fmt::Display for Bytes {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} bytes", self.0)
    }
}

/// Host scheduling profile.
#[derive(Debug, PartialEq, Eq)]
pub enum Profile {
    /// M2 Pro 32 GiB profile.
    EcoStream,
    /// M3 Max 48 GiB / 40 core profile.
    BalancedFast,
}

impl Profile {
    /// Human-readable profile name.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::EcoStream => "EcoStream",
            Self::BalancedFast => "BalancedFast",
        }
    }

    /// Default engine budget.
    pub fn default_cap(&self) -> Bytes {
        match self {
            Self::EcoStream => Bytes::gib(18),
            Self::BalancedFast => Bytes::gib(28),
        }
    }

    /// Highest allowed engine budget.
    pub fn max_cap(&self) -> Bytes {
        match self {
            Self::EcoStream => Bytes::gib(20),
            Self::BalancedFast => Bytes::gib(32),
        }
    }

    /// Minimum reserve of physical memory for other work.
    pub fn min_reserve(&self) -> Bytes {
        match self {
            Self::EcoStream => Bytes::gib(12),
            Self::BalancedFast => Bytes::gib(16),
        }
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Known host chip families. Other Apple Silicon and non-Apple hosts are
/// explicit `Other` hardware that requires explicit profile and cap options.
#[derive(Debug, PartialEq, Eq)]
pub enum Chip {
    M2Pro,
    M3Max,
    Other,
}

/// Hardware description consumed by pure admission.
#[derive(Debug, PartialEq, Eq)]
pub struct Hardware {
    /// Total physical memory.
    pub physical_ram: Bytes,
    /// Chip family reported by host discovery.
    pub chip: Chip,
    /// GPU core count when the host inventory provides it.
    pub gpu_cores: Option<u16>,
    /// Whether the GPU uses unified memory with the host.
    pub unified_memory: bool,
    /// Whether a Metal device is present.
    pub metal_device: bool,
    /// Reported independent device working-set limit, if available.
    pub working_set_limit: Option<Bytes>,
    /// Largest supported individual buffer, if reported.
    pub max_buffer_bytes: Option<Bytes>,
    /// Largest supported binding, if reported.
    pub max_binding_bytes: Option<Bytes>,
}

/// Logical component names used in reports and typed deficits.
#[derive(Debug, PartialEq, Eq)]
pub enum ComponentKind {
    WeightWindows,
    PleWindows,
    ScratchArena,
    TransferSlots,
    ActiveState,
    DraftSlots,
    SpeculativeCopies,
    CachePool,
    HostBuffers,
    ProcessHeadroom,
    SharedSavings,
    PlannedPeak,
    GpuSubtotal,
    LargestBuffer,
    LargestBinding,
}

impl ComponentKind {
    /// Human-readable component name.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::WeightWindows => "weight windows",
            Self::PleWindows => "PLE windows",
            Self::ScratchArena => "scratch arena",
            Self::TransferSlots => "transfer slots",
            Self::ActiveState => "active state",
            Self::DraftSlots => "draft slots",
            Self::SpeculativeCopies => "speculative copies",
            Self::CachePool => "cache pool",
            Self::HostBuffers => "host buffers",
            Self::ProcessHeadroom => "process headroom",
            Self::SharedSavings => "shared allocation savings",
            Self::PlannedPeak => "planned peak",
            Self::GpuSubtotal => "GPU subtotal",
            Self::LargestBuffer => "largest buffer",
            Self::LargestBinding => "largest binding",
        }
    }

    fn is_storage(&self) -> bool {
        matches!(
            self,
            Self::WeightWindows
                | Self::PleWindows
                | Self::ScratchArena
                | Self::TransferSlots
                | Self::ActiveState
                | Self::DraftSlots
                | Self::SpeculativeCopies
                | Self::CachePool
                | Self::HostBuffers
        )
    }

    fn is_gpu_resident(&self) -> bool {
        matches!(
            self,
            Self::WeightWindows
                | Self::PleWindows
                | Self::ScratchArena
                | Self::TransferSlots
                | Self::ActiveState
                | Self::DraftSlots
                | Self::SpeculativeCopies
                | Self::CachePool
        )
    }
}

impl fmt::Display for ComponentKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

struct SharedViews {
    first: ComponentKind,
    second: ComponentKind,
}

const MAX_SHARED_VIEWS: usize = 4;

/// Error when attaching a shared backing allocation view.
#[derive(Debug, PartialEq, Eq)]
pub enum SharedViewError {
    /// A component kind was used twice in shared-view declarations.
    Duplicate,
    /// The pair repeats one kind or names a non-storage component.
    Invalid,
}

impl fmt::Display for SharedViewError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Duplicate => "component kind already participates in shared views",
            Self::Invalid => "shared view must name two distinct storage components",
        })
    }
}

impl Error for SharedViewError {}

/// Component byte counts before admission. Set shared views when two
/// components are views of one backing allocation; admission counts that
/// backing storage once while still reporting each raw component.
pub struct Requirements {
    pub weight_windows: Bytes,
    pub ple_windows: Bytes,
    pub scratch_arena: Bytes,
    pub transfer_slots: Bytes,
    pub active_state: Bytes,
    pub draft_slots: Bytes,
    pub speculative_copies: Bytes,
    pub cache_pool: Bytes,
    pub host_buffers: Bytes,
    pub largest_buffer: Bytes,
    pub largest_binding: Bytes,
    shared_views: [Option<SharedViews>; MAX_SHARED_VIEWS],
}

impl Default for Requirements {
    fn default() -> Self {
        Self {
            weight_windows: Bytes::ZERO,
            ple_windows: Bytes::ZERO,
            scratch_arena: Bytes::ZERO,
            transfer_slots: Bytes::ZERO,
            active_state: Bytes::ZERO,
            draft_slots: Bytes::ZERO,
            speculative_copies: Bytes::ZERO,
            cache_pool: Bytes::ZERO,
            host_buffers: Bytes::ZERO,
            largest_buffer: Bytes::ZERO,
            largest_binding: Bytes::ZERO,
            shared_views: [const { None }; MAX_SHARED_VIEWS],
        }
    }
}

impl Requirements {
    /// Zeroed requirements.
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare that two storage components are views of the same backing
    /// allocation. The larger view's bytes are counted once in the planned
    /// peak, and the smaller view is reported as shared savings.
    pub fn share_allocation(
        &mut self,
        first: ComponentKind,
        second: ComponentKind,
    ) -> Result<(), SharedViewError> {
        if first == second || !first.is_storage() || !second.is_storage() {
            return Err(SharedViewError::Invalid);
        }
        for pair in self.shared_views.iter().flatten() {
            if pair.first == first
                || pair.first == second
                || pair.second == first
                || pair.second == second
            {
                return Err(SharedViewError::Duplicate);
            }
        }
        if let Some(slot) = self.shared_views.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(SharedViews { first, second });
            Ok(())
        } else {
            Err(SharedViewError::Duplicate)
        }
    }

    fn bytes(&self, kind: &ComponentKind) -> Bytes {
        match kind {
            ComponentKind::WeightWindows => Bytes::new(self.weight_windows.as_u64()),
            ComponentKind::PleWindows => Bytes::new(self.ple_windows.as_u64()),
            ComponentKind::ScratchArena => Bytes::new(self.scratch_arena.as_u64()),
            ComponentKind::TransferSlots => Bytes::new(self.transfer_slots.as_u64()),
            ComponentKind::ActiveState => Bytes::new(self.active_state.as_u64()),
            ComponentKind::DraftSlots => Bytes::new(self.draft_slots.as_u64()),
            ComponentKind::SpeculativeCopies => Bytes::new(self.speculative_copies.as_u64()),
            ComponentKind::CachePool => Bytes::new(self.cache_pool.as_u64()),
            ComponentKind::HostBuffers => Bytes::new(self.host_buffers.as_u64()),
            _ => Bytes::ZERO,
        }
    }
}

/// Explicit admission overrides.
#[derive(Debug, PartialEq, Eq, Default)]
pub struct Options {
    /// Explicit scheduling profile.
    pub profile: Option<Profile>,
    /// Explicit engine cap.
    pub cap: Option<Bytes>,
    /// Measured empty-process peak used to derive headroom.
    pub measured_empty_process_peak: Option<Bytes>,
}

/// Component values reported on both acceptance and refusal.
#[derive(Debug, PartialEq, Eq)]
pub struct Components {
    pub weight_windows: Bytes,
    pub ple_windows: Bytes,
    pub scratch_arena: Bytes,
    pub transfer_slots: Bytes,
    pub active_state: Bytes,
    pub draft_slots: Bytes,
    pub speculative_copies: Bytes,
    pub cache_pool: Bytes,
    pub host_buffers: Bytes,
    pub process_headroom: Bytes,
}

/// Typed admission failure.
#[derive(Debug, PartialEq, Eq)]
pub enum FailureKind {
    MissingUnifiedMemory,
    MissingMetalDevice,
    MissingExplicitProfile,
    MissingExplicitCap,
    ProfileMismatch,
    CapAboveProfileMaximum,
    CapAbovePhysicalReserve,
    ReserveExceedsPhysicalRam,
    Overflow,
    CapExceeded,
    GpuDeviceLimitExceeded,
    BufferLimitExceeded,
    BindingLimitExceeded,
}

impl FailureKind {
    /// Human-readable failure category.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::MissingUnifiedMemory => "missing unified memory",
            Self::MissingMetalDevice => "missing Metal device",
            Self::MissingExplicitProfile => "missing explicit profile",
            Self::MissingExplicitCap => "missing explicit cap",
            Self::ProfileMismatch => "profile does not match hardware",
            Self::CapAboveProfileMaximum => "cap above profile maximum",
            Self::CapAbovePhysicalReserve => "cap violates physical reserve",
            Self::ReserveExceedsPhysicalRam => "reserve exceeds physical RAM",
            Self::Overflow => "byte arithmetic overflow",
            Self::CapExceeded => "planned peak exceeds cap",
            Self::GpuDeviceLimitExceeded => "GPU subtotal exceeds device limit",
            Self::BufferLimitExceeded => "largest buffer exceeds device limit",
            Self::BindingLimitExceeded => "largest binding exceeds device limit",
        }
    }
}

impl fmt::Display for FailureKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A typed deficit that retains the component report.
#[derive(Debug, PartialEq, Eq)]
pub struct BudgetError {
    pub kind: FailureKind,
    pub component: Option<ComponentKind>,
    pub requested: Option<Bytes>,
    pub limit: Option<Bytes>,
    pub components: Components,
}

impl fmt::Display for BudgetError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.kind.name())?;
        if let Some(component) = &self.component {
            write!(formatter, " ({component})")?;
        }
        if let Some(requested) = &self.requested {
            write!(formatter, ": requested {requested}")?;
        }
        if let Some(limit) = &self.limit {
            write!(formatter, ", limit {limit}")?;
        }
        Ok(())
    }
}

impl Error for BudgetError {}

/// Accepted memory plan.
#[derive(Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    /// Validated engine cap.
    pub cap: Bytes,
    /// Selected profile.
    pub profile: Profile,
    /// Whether hardware matches a pinned profile configuration.
    pub qualified: bool,
    /// GPU core count when known.
    pub gpu_cores: Option<u16>,
    /// Independent device working-set limit, if reported.
    pub working_set_limit: Option<Bytes>,
    /// Effective GPU budget: minimum of cap and reported working-set limit.
    pub gpu_budget: Bytes,
    /// Peak byte total admitted against the cap.
    pub planned_peak: Bytes,
    /// GPU-resident subtotal admitted against the GPU budget.
    pub gpu_subtotal: Bytes,
    /// Savings from shared backing-allocation views.
    pub shared_savings: Bytes,
    /// Raw component report.
    pub components: Components,
    /// Largest individual buffer requirement.
    pub largest_buffer: Bytes,
    /// Largest individual binding requirement.
    pub largest_binding: Bytes,
}

fn failure(
    kind: FailureKind,
    component: Option<ComponentKind>,
    requested: Option<Bytes>,
    limit: Option<Bytes>,
    components: Components,
) -> BudgetError {
    BudgetError {
        kind,
        component,
        requested,
        limit,
        components,
    }
}

fn headroom(measured_empty_process_peak: Option<&Bytes>) -> Option<Bytes> {
    let minimum = Bytes::new(MINIMUM_HEADROOM_BYTES);
    match measured_empty_process_peak {
        Some(peak) => peak
            .as_u64()
            .checked_add(HEADROOM_ALLOWANCE_BYTES)
            .map(Bytes::new)
            .map(|measured| measured.max(Bytes::new(MINIMUM_HEADROOM_BYTES))),
        None => Some(minimum),
    }
}

fn raw_components(requirements: &Requirements, process_headroom: u64) -> Components {
    Components {
        weight_windows: Bytes::new(requirements.weight_windows.as_u64()),
        ple_windows: Bytes::new(requirements.ple_windows.as_u64()),
        scratch_arena: Bytes::new(requirements.scratch_arena.as_u64()),
        transfer_slots: Bytes::new(requirements.transfer_slots.as_u64()),
        active_state: Bytes::new(requirements.active_state.as_u64()),
        draft_slots: Bytes::new(requirements.draft_slots.as_u64()),
        speculative_copies: Bytes::new(requirements.speculative_copies.as_u64()),
        cache_pool: Bytes::new(requirements.cache_pool.as_u64()),
        host_buffers: Bytes::new(requirements.host_buffers.as_u64()),
        process_headroom: Bytes::new(process_headroom),
    }
}

fn duplicate_profile(profile: &Profile) -> Profile {
    match profile {
        Profile::EcoStream => Profile::EcoStream,
        Profile::BalancedFast => Profile::BalancedFast,
    }
}

fn known_profile(hardware: &Hardware) -> Option<Profile> {
    if hardware.chip == Chip::M2Pro && hardware.physical_ram.as_u64() == Bytes::gib(32).as_u64() {
        return Some(Profile::EcoStream);
    }
    if hardware.chip == Chip::M3Max
        && hardware.physical_ram.as_u64() == Bytes::gib(48).as_u64()
        && hardware.gpu_cores == Some(40)
    {
        return Some(Profile::BalancedFast);
    }
    None
}

/// Admit a memory plan against a hardware profile and explicit overrides.
pub fn plan(
    hardware: &Hardware,
    requirements: &Requirements,
    options: &Options,
) -> Result<MemoryPlan, BudgetError> {
    let headroom = match headroom(options.measured_empty_process_peak.as_ref()) {
        Some(headroom) => headroom,
        None => {
            let components = raw_components(requirements, 0);
            return Err(failure(
                FailureKind::Overflow,
                Some(ComponentKind::ProcessHeadroom),
                None,
                None,
                components,
            ));
        }
    };
    let components = raw_components(requirements, headroom.as_u64());

    let total: u128 = [
        requirements.weight_windows.as_u64(),
        requirements.ple_windows.as_u64(),
        requirements.scratch_arena.as_u64(),
        requirements.transfer_slots.as_u64(),
        requirements.active_state.as_u64(),
        requirements.draft_slots.as_u64(),
        requirements.speculative_copies.as_u64(),
        requirements.cache_pool.as_u64(),
        requirements.host_buffers.as_u64(),
    ]
    .into_iter()
    .map(u128::from)
    .sum();
    let gpu_total: u128 = [
        requirements.weight_windows.as_u64(),
        requirements.ple_windows.as_u64(),
        requirements.scratch_arena.as_u64(),
        requirements.transfer_slots.as_u64(),
        requirements.active_state.as_u64(),
        requirements.draft_slots.as_u64(),
        requirements.speculative_copies.as_u64(),
        requirements.cache_pool.as_u64(),
    ]
    .into_iter()
    .map(u128::from)
    .sum();
    let mut savings: u128 = 0;
    let mut gpu_savings: u128 = 0;
    for slot in &requirements.shared_views {
        let Some(pair) = slot else {
            continue;
        };
        let first = requirements.bytes(&pair.first);
        let second = requirements.bytes(&pair.second);
        let saving = u128::from(first.min(second).as_u64());
        savings += saving;
        if pair.first.is_gpu_resident() && pair.second.is_gpu_resident() {
            gpu_savings += saving;
        }
    }
    let planned_peak = match u64::try_from(total - savings + u128::from(headroom.as_u64())) {
        Ok(value) => Bytes::new(value),
        Err(_) => {
            return Err(failure(
                FailureKind::Overflow,
                Some(ComponentKind::PlannedPeak),
                None,
                None,
                components,
            ));
        }
    };
    let gpu_subtotal = match u64::try_from(gpu_total - gpu_savings) {
        Ok(value) => Bytes::new(value),
        Err(_) => {
            return Err(failure(
                FailureKind::Overflow,
                Some(ComponentKind::GpuSubtotal),
                None,
                None,
                components,
            ));
        }
    };
    let shared_savings = match u64::try_from(savings) {
        Ok(value) => Bytes::new(value),
        Err(_) => {
            return Err(failure(
                FailureKind::Overflow,
                Some(ComponentKind::SharedSavings),
                None,
                None,
                components,
            ));
        }
    };

    if !hardware.unified_memory {
        return Err(failure(
            FailureKind::MissingUnifiedMemory,
            None,
            None,
            None,
            components,
        ));
    }
    if !hardware.metal_device {
        return Err(failure(
            FailureKind::MissingMetalDevice,
            None,
            None,
            None,
            components,
        ));
    }

    let known = known_profile(hardware);
    let (profile, qualified) = match known {
        Some(known_profile) => {
            if let Some(requested) = &options.profile {
                if requested != &known_profile {
                    return Err(failure(
                        FailureKind::ProfileMismatch,
                        None,
                        None,
                        None,
                        components,
                    ));
                }
            }
            (duplicate_profile(&known_profile), true)
        }
        None => {
            let Some(requested_profile) = &options.profile else {
                return Err(failure(
                    FailureKind::MissingExplicitProfile,
                    None,
                    None,
                    None,
                    components,
                ));
            };
            if options.cap.is_none() {
                return Err(failure(
                    FailureKind::MissingExplicitCap,
                    None,
                    None,
                    None,
                    components,
                ));
            }
            (duplicate_profile(requested_profile), false)
        }
    };

    let maximum = profile.max_cap();
    let reserve_limit =
        match Bytes::new(hardware.physical_ram.as_u64()).checked_sub(profile.min_reserve()) {
            Some(limit) => limit,
            None => {
                return Err(failure(
                    FailureKind::ReserveExceedsPhysicalRam,
                    None,
                    Some(Bytes::new(profile.min_reserve().as_u64())),
                    Some(Bytes::new(hardware.physical_ram.as_u64())),
                    components,
                ));
            }
        };
    let cap = match &options.cap {
        Some(requested) => {
            if requested.as_u64() > maximum.as_u64() {
                return Err(failure(
                    FailureKind::CapAboveProfileMaximum,
                    None,
                    Some(Bytes::new(requested.as_u64())),
                    Some(Bytes::new(maximum.as_u64())),
                    components,
                ));
            }
            if requested.as_u64() > reserve_limit.as_u64() {
                return Err(failure(
                    FailureKind::CapAbovePhysicalReserve,
                    None,
                    Some(Bytes::new(requested.as_u64())),
                    Some(Bytes::new(reserve_limit.as_u64())),
                    components,
                ));
            }
            Bytes::new(requested.as_u64())
        }
        None => profile.default_cap(),
    };

    let gpu_budget = match &hardware.working_set_limit {
        Some(limit) => Bytes::new(cap.as_u64()).min(Bytes::new(limit.as_u64())),
        None => Bytes::new(cap.as_u64()),
    };
    if let Some(limit) = &hardware.max_buffer_bytes {
        if requirements.largest_buffer.as_u64() > limit.as_u64() {
            return Err(failure(
                FailureKind::BufferLimitExceeded,
                Some(ComponentKind::LargestBuffer),
                Some(Bytes::new(requirements.largest_buffer.as_u64())),
                Some(Bytes::new(limit.as_u64())),
                components,
            ));
        }
    }
    if let Some(limit) = &hardware.max_binding_bytes {
        if requirements.largest_binding.as_u64() > limit.as_u64() {
            return Err(failure(
                FailureKind::BindingLimitExceeded,
                Some(ComponentKind::LargestBinding),
                Some(Bytes::new(requirements.largest_binding.as_u64())),
                Some(Bytes::new(limit.as_u64())),
                components,
            ));
        }
    }
    if planned_peak.as_u64() > cap.as_u64() {
        return Err(failure(
            FailureKind::CapExceeded,
            Some(ComponentKind::PlannedPeak),
            Some(Bytes::new(planned_peak.as_u64())),
            Some(Bytes::new(cap.as_u64())),
            components,
        ));
    }
    if gpu_subtotal.as_u64() > gpu_budget.as_u64() {
        return Err(failure(
            FailureKind::GpuDeviceLimitExceeded,
            Some(ComponentKind::GpuSubtotal),
            Some(Bytes::new(gpu_subtotal.as_u64())),
            Some(Bytes::new(gpu_budget.as_u64())),
            components,
        ));
    }

    Ok(MemoryPlan {
        cap,
        profile,
        qualified,
        gpu_cores: hardware.gpu_cores,
        working_set_limit: hardware
            .working_set_limit
            .as_ref()
            .map(|limit| Bytes::new(limit.as_u64())),
        gpu_budget,
        planned_peak,
        gpu_subtotal,
        shared_savings,
        components,
        largest_buffer: Bytes::new(requirements.largest_buffer.as_u64()),
        largest_binding: Bytes::new(requirements.largest_binding.as_u64()),
    })
}
