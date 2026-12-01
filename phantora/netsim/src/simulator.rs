use std::cell::RefCell;
use std::collections::BinaryHeap;
use std::rc::Rc;
use std::time;
use std::{cmp::Reverse, fmt::Debug};

use fnv::{FnvBuildHasher, FnvHashMap};
use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use smallvec::{smallvec, SmallVec};
use thiserror::Error;

use crate::{
    app::{AppEvent, AppEventKind, Application, Replayer},
    bandwidth::{self, Bandwidth, BandwidthTrait},
    cluster::{fnv1a, splitmix64, Cluster, Link, LinkIx, Route, RouteHint, Topology},
    timer::{OnceTimer, Timer, TimerKind},
};
use crate::{
    Duration, FairnessModel, Flow, TenantId, Timestamp, ToStdDuration, Token, Trace, TraceRecord,
    TIMER_ID,
};

type HashMap<K, V> = IndexMap<K, V, FnvBuildHasher>;
type HashMapValues<'a, K, V> = indexmap::map::Values<'a, K, V>;
type HashMapValuesMut<'a, K, V> = indexmap::map::ValuesMut<'a, K, V>;

pub const LOOPBACK_SPEED_GBPS: u64 = 400; // 400Gbps

#[derive(Debug, Clone, PartialEq)]
pub enum OnEventResult {
    SimulationFinished,
    Ok,
    /// Tokens of the flows the rollback revived (running again, so they finish again later).
    Rollback(Vec<Option<Token>>),
}

/// The simulator driver API
pub trait Executor<'a> {
    fn run_with_trace(&mut self, trace: Trace) -> Trace;
    fn run_with_application<T>(&mut self, app: Box<dyn Application<Output = T> + 'a>) -> T;
    /// Allow the simulator to take event from the outside world.
    fn on_event(&mut self, event: Event) -> OnEventResult;
    fn run_one_step(&mut self, until: Option<Timestamp>) -> AppEvent;
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimulatorSetting {
    #[serde(serialize_with = "serialize_bandwidth")]
    #[serde(deserialize_with = "deserialize_bandwidth")]
    pub loopback_speed: Bandwidth,
    pub fairness: FairnessModel,
    /// Seed of the equal-cost multipath choice (see `EcmpRouting`); `ecmp_seed` in
    /// the netconfig's [simulator] table, default 0.
    #[serde(default)]
    pub ecmp_seed: u64,
}

impl Default for SimulatorSetting {
    fn default() -> Self {
        Self {
            fairness: FairnessModel::default(),
            loopback_speed: LOOPBACK_SPEED_GBPS.gbps(),
            ecmp_seed: 0,
        }
    }
}

/// Picks, for each flow, one of the equal shortest paths between its two hosts, at
/// random but reproducibly: the path hash is a fixed function (SplitMix64 / FNV-1a,
/// no std hasher, no RNG state) of
///   (seed, source host, destination host, flow size in bytes, n),
/// where n is how many earlier flows of this simulation had the same source,
/// destination and size. It does not depend on wall-clock arrival order, on the
/// flow's global id, or on simulated time; the only order it depends on is the order
/// in which flows of identical (source, destination, size) are added, and those are
/// interchangeable. Hosts are the network's names (`host_<i>`, after host mapping).
#[derive(Debug, Default)]
pub struct EcmpRouting {
    seed: u64,
    seen: FnvHashMap<(String, String, usize), u64>,
}

impl EcmpRouting {
    pub fn new(seed: u64) -> Self {
        EcmpRouting {
            seed,
            seen: FnvHashMap::default(),
        }
    }

    /// The path hash of the next flow from `src` to `dst` of `bytes` bytes.
    pub fn next_path_hash(&mut self, src: &str, dst: &str, bytes: usize) -> u64 {
        let n = self
            .seen
            .entry((src.to_owned(), dst.to_owned(), bytes))
            .or_insert(0);
        let h = ecmp_path_hash(self.seed, src, dst, bytes, *n);
        *n += 1;
        h
    }
}

/// The path hash of the `n`-th flow (from 0) from `src` to `dst` of `bytes` bytes.
pub fn ecmp_path_hash(seed: u64, src: &str, dst: &str, bytes: usize, n: u64) -> u64 {
    let mut h = splitmix64(seed);
    h = splitmix64(h ^ fnv1a(src));
    h = splitmix64(h ^ fnv1a(dst));
    h = splitmix64(h ^ bytes as u64);
    splitmix64(h ^ n)
}

fn serialize_bandwidth<S>(bw: &Bandwidth, se: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    let s = bw.to_string();
    s.serialize(se)
}

fn deserialize_bandwidth<'de, D>(de: D) -> Result<Bandwidth, D::Error>
where
    D: Deserializer<'de>,
{
    let f: f64 = Deserialize::deserialize(de)?;
    Ok(f.gbps())
}

type HostMapping = FnvHashMap<String, String>;

#[derive(Debug, Clone)]
pub struct SimulatorBuilder {
    cluster: Option<Cluster>,
    setting: SimulatorSetting,
    // Real world hostname to "host_{i}" (the naming convention used in `cluster::Cluster`)
    host_mapping: Option<HostMapping>,
}

#[derive(Debug, Error)]
pub enum Error {
    #[error("Cluster not provided")]
    EmptyCluster,
}

impl Default for SimulatorBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SimulatorBuilder {
    pub fn new() -> Self {
        SimulatorBuilder {
            cluster: None,
            setting: Default::default(),
            host_mapping: None,
        }
    }

    pub fn with_setting(&mut self, setting: SimulatorSetting) -> &mut Self {
        self.setting = setting;
        self
    }

    pub fn host_mapping(&mut self, host_mapping: Vec<String>) -> &mut Self {
        self.host_mapping = Some(
            host_mapping
                .into_iter()
                .enumerate()
                .map(|(i, h)| (h, format!("host_{}", i)))
                .collect(),
        );
        self
    }

    pub fn cluster(&mut self, cluster: Cluster) -> &mut Self {
        self.cluster = Some(cluster);
        self
    }

    pub fn fairness(&mut self, fairness: FairnessModel) -> &mut Self {
        self.setting.fairness = fairness;
        self
    }

    pub fn loopback_speed(&mut self, loopback_speed: Bandwidth) -> &mut Self {
        self.setting.loopback_speed = loopback_speed;
        self
    }

    pub fn build(&mut self) -> Result<Simulator, Error> {
        if self.cluster.is_none() {
            return Err(Error::EmptyCluster);
        }

        Ok(Simulator {
            cluster: self.cluster.take().unwrap(),
            ts: 0,
            state: NetState {
                ecmp: EcmpRouting::new(self.setting.ecmp_seed),
                ..NetState::default()
            },
            timers: BinaryHeap::<Box<dyn Timer>>::new(),
            setting: self.setting,
            host_mapping: self.host_mapping.take(),
            recorder: crate::record::Recorder::from_build(),
            groups: if std::env::var("PHANTORA_NETSIM_GROUPS").map_or(true, |v| v != "0") {
                Some(Groups {
                    router: NetState { ecmp: EcmpRouting::new(self.setting.ecmp_seed), ..NetState::default() },
                    ..Groups::default()
                })
            } else {
                None
            },
        })
    }
}

/// The flow-level simulator.
pub struct Simulator {
    cluster: Cluster,
    ts: Timestamp,
    state: NetState,
    timers: BinaryHeap<Box<dyn Timer>>,
    // setting
    setting: SimulatorSetting,
    host_mapping: Option<HostMapping>,
    /// Every call and its result, when built with PHANTORA_NETSIM_RECORD (see `record`).
    recorder: Option<crate::record::Recorder>,
    /// Flows in groups with their own clocks (default); None: one group, as before.
    groups: Option<Groups>,
}

macro_rules! calc_delta_on_group {
    ($total_bw:expr, $m:expr) => {{
        let mut consumed_bw = 0.0;
        let mut num_active_objects = 0;
        let mut num_active_flows = Vec::new();
        let mut min_inc_to_max_rate = f64::MAX;
        for fs in $m.values() {
            let mut active_flows_per_object = 0;
            for f in fs {
                let f = f.borrow();
                consumed_bw += f.speed;
                if !f.converged {
                    active_flows_per_object += 1;
                    assert!(f.speed < f.max_rate.val() as f64 + 10.0, "flow: {:?}", f);
                    min_inc_to_max_rate =
                        min_inc_to_max_rate.min(f.max_rate.val() as f64 - f.speed);
                }
            }

            num_active_objects += (active_flows_per_object > 0) as usize;
            num_active_flows.push(active_flows_per_object);
        }

        assert_ne!(num_active_objects, 0);

        let bw_inc_per_object = if $total_bw < (consumed_bw / 1e9).gbps() {
            0.gbps()
        } else {
            ($total_bw - (consumed_bw / 1e9).gbps()) / num_active_objects as f64
        };

        let mut min_inc = bw_inc_per_object.min((min_inc_to_max_rate / 1e9).gbps());

        // set when a flow will converge
        for (i, fs) in $m.values_mut().enumerate() {
            if num_active_flows[i] == 0 {
                continue;
            }
            let speed_inc_per_object = bw_inc_per_object / num_active_flows[i] as f64;
            min_inc = min_inc.min(speed_inc_per_object);

            let speed_inc_per_object_f64 = speed_inc_per_object.val() as f64;
            for f in fs {
                let mut f = f.borrow_mut();
                f.speed_bound = f.speed_bound.min(f.speed + speed_inc_per_object_f64);
            }
        }

        min_inc
    }};
}

impl Simulator {
    pub fn new(cluster: Cluster) -> Self {
        Simulator {
            cluster,
            ts: 0,
            state: Default::default(),
            timers: BinaryHeap::new(),
            setting: SimulatorSetting::default(),
            host_mapping: None,
            recorder: None,
            groups: None,
        }
    }

    pub fn suspend(&mut self, _path: &std::path::Path) {
        // dump all running states of the simulator
        unimplemented!();
    }

    pub fn resume(&mut self, _path: &std::path::Path) {
        // resume from the previous saved state
        unimplemented!();
    }

    #[inline]
    pub fn update_flow_start_ts(&mut self, flow: &Flow, new_ts_ns: Timestamp) {
        if let Some(r) = self.recorder.as_mut() {
            r.write(&crate::record::Call::UpdateStart { flow: flow.clone(), new_ts: new_ts_ns });
        }
        if self.groups.is_some() {
            self.update_flow_start_ts_grouped(flow, new_ts_ns);
            return;
        }
        self.state.update_flow_start_ts(flow, new_ts_ns);
    }

    /// Write out buffered recorded calls (no-op unless recording).
    pub fn flush_record(&mut self) {
        if let Some(r) = self.recorder.as_mut() {
            r.flush();
        }
    }

    fn register_once(
        &mut self,
        next_ready: Timestamp,
        token: Option<Token>,
        timer_id: Option<TimerId>,
    ) {
        self.timers
            .push(Box::new(OnceTimer::new(next_ready, token, timer_id)));
    }

    fn calc_delta_per_flow(total_bw: Bandwidth, fs: &mut FlowSet) -> Bandwidth {
        let (num_active, consumed_bw, min_inc) = fs.iter().fold((0, 0.0, f64::MAX), |acc, f| {
            let f = f.borrow();
            assert!(f.speed <= f.max_rate.val() as f64 + 10.0, "f: {:?}", f);
            (
                acc.0 + !f.converged as usize,
                acc.1 + f.speed,
                acc.2.min(if f.converged {
                    f.max_rate.val() as f64 - f.speed
                } else {
                    f64::MAX
                }),
            )
        });
        // COMMENT(cjr): due to precision issue, here consumed_bw can be a little bigger than bw
        let mut bw_inc = if total_bw < (consumed_bw / 1e9).gbps() {
            0.gbps()
        } else {
            (total_bw - (consumed_bw / 1e9).gbps()) / num_active as f64
        };

        // some flows may reach its max_rate earlier
        bw_inc = bw_inc.min((min_inc / 1e9).gbps());

        // set when a flow will converge
        fs.iter_mut()
            .map(|f| f.borrow_mut())
            .for_each(|mut f| f.speed_bound = f.speed_bound.min(f.speed + bw_inc.val() as f64));
        bw_inc
    }

    fn calc_delta_groupped(total_bw: Bandwidth, fs: &mut FlowSet) -> Bandwidth {
        match fs {
            FlowSet::GroupByVmPair(m) => {
                calc_delta_on_group!(total_bw, m)
            }
            FlowSet::GroupByTenant(m) => {
                calc_delta_on_group!(total_bw, m)
            }
            _ => panic!("flows must be groupped by some label"),
        }
    }

    fn calc_delta(fairness: FairnessModel, l: &Link, fs: &mut FlowSet) -> Bandwidth {
        match fairness {
            FairnessModel::PerFlowMaxMin => Self::calc_delta_per_flow(l.bandwidth, fs),
            FairnessModel::PerVmPairMaxMin => Self::calc_delta_groupped(l.bandwidth, fs),
            FairnessModel::TenantFlowMaxMin => Self::calc_delta_groupped(l.bandwidth, fs),
        }
    }

    fn proceed(&mut self, ts_inc: Duration) -> Vec<TraceRecord> {
        // complete some flows
        let t = crate::prof::time(crate::prof::K::NsCompleteFlows);
        let comp_flows = self.state.complete_flows(self.ts, ts_inc);
        drop(t);

        // start new ready flows
        self.ts += ts_inc;
        let _t = crate::prof::time(crate::prof::K::NsEmitReady);
        self.state.emit_ready_flows(self.ts);

        comp_flows
    }

    fn max_min_fairness_converge(&mut self) {
        Self::converge_state(&mut self.state, &self.setting, &self.cluster);
    }

    fn converge_state(state: &mut NetState, setting: &SimulatorSetting, cluster: &Cluster) {
        let _t = crate::prof::time(crate::prof::K::NsConverge);
        let mut converged = 0;
        let active_flows = state.running_flows.len();
        state.running_flows.iter().for_each(|f| {
            let mut f = f.borrow_mut();
            if f.is_loopback() {
                f.speed_bound = setting.loopback_speed.val() as f64;
                f.converged = true;
                f.speed = setting.loopback_speed.val() as f64;
                converged += 1;
            } else {
                f.speed_bound = f.max_rate.val() as f64;
                f.converged = false;
                f.speed = 0.0;
            }
        });

        let fairness = setting.fairness;
        while converged < active_flows {
            // find the bottleneck link
            let bw = state
                .link_flows
                .iter_mut()
                .filter(|(_, fs)| fs.iter().any(|f| !f.borrow().converged)) // this seems to be redundant
                .map(|(l, fs)| {
                    assert!(!fs.is_empty());
                    let link = &cluster[*l];
                    Simulator::calc_delta(fairness, link, fs)
                })
                .min()
                .unwrap_or_else(|| {
                    panic!(
                        "converged: {} vs active: {}\n=== running_flows: {:?}\n=== link_flows: {:?}",
                        converged, active_flows,
                        state.running_flows, state.link_flows
                    )
                });

            let speed_inc = bw.val() as f64;

            // increase the speed of all active flows
            for f in &state.running_flows {
                let mut f = f.borrow_mut();
                if !f.converged {
                    f.speed += speed_inc;
                    // TODO(cjr): be careful about this
                    if f.speed + 1e-10 >= f.speed_bound {
                        f.converged = true;
                        converged += 1;
                    } else {
                        f.speed_bound = f.max_rate.val() as f64;
                    }
                }
            }
        }
    }

    fn max_min_fairness(&mut self, until: Option<Timestamp>) -> AppEventKind {
        loop {
            drop(crate::prof::time(crate::prof::K::NsLoopIter));
            if self.ts >= until.unwrap_or(Timestamp::max_value()) {
                break AppEventKind::FlowComplete(vec![]);
            }

            if self.state.running_flows.is_empty()
                && self.state.flow_bufs.is_empty()
                && self.timers.is_empty()
            {
                break AppEventKind::FlowComplete(vec![]);
            }

            // TODO(cjr): Optimization: if netstate hasn't been changed
            // (i.e. new newly added or completed flows), then skip max_min_fairness_converge.
            // compute a fair share of bandwidth allocation
            self.max_min_fairness_converge();
            log::trace!(
                "after max_min_fairness converged, ts: {:?}, running flows: {:#?}\nnumber of ready flows: {}",
                self.ts.to_dura(),
                self.state.running_flows,
                self.state.flow_bufs.len(),
            );
            // all FlowStates are converged

            let t_next = crate::prof::time(crate::prof::K::NsNextTime);
            // find the next flow to complete
            let first_complete_time = self
                .state
                .running_flows
                .iter()
                .map(|f| f.borrow().time_to_complete() + self.ts)
                .min();

            // find the next flow to start
            let first_ready_time = self.state.flow_bufs.peek().map(|(_, fs)| fs.0.borrow().ts);

            // get min from first_complete_time and first_ready_time, both could be None
            let ts_inc = first_complete_time
                .into_iter()
                .chain(first_ready_time)
                .chain(self.timers.peek().map(|x| x.next_alert()))
                .chain(until)
                .min()
                .expect("running flows, ready flows, and timers are all empty")
                - self.ts;

            drop(t_next);
            log::trace!("self.ts: {}, ts_inc: {}", self.ts, ts_inc);
            assert!(
                !(first_complete_time.is_none()
                    && first_ready_time.is_none()
                    && self.timers.is_empty())
            );

            // if it is not due to until, it must be the timer
            // jianxing: not sure if it's still the case now
            if ts_inc == 0 {
                // the next event should be the timer event
                if let Some(timer) = self.timers.peek() {
                    // if timer.next_alert() != self.ts {
                    //     log::warn!(
                    //         "ts_inc = 0, while next alert ts: {}, self.ts: {}",
                    //         timer.next_alert(),
                    //         self.ts
                    //     );
                    // }
                    if timer.next_alert() == self.ts {
                        if timer.kind() == TimerKind::Once {
                            let timer = self.timers.pop().unwrap();
                            let once_timer = timer.as_any().downcast_ref::<OnceTimer>().unwrap();
                            log::trace!("{:?}", once_timer);
                            let token = once_timer.token;
                            let timer_id = once_timer.timer_id;
                            if timer_id.is_some() {
                                break AppEventKind::AdapterNotification(token, timer_id.unwrap());
                            } else {
                                break AppEventKind::UserNotification(token);
                            }
                        }
                    }
                }
            }

            // assert!(
            //     ts_inc > 0
            //         || (ts_inc == 0
            //             && (self
            //                 .timers
            //                 .peek()
            //                 .and_then(|timer| if timer.kind() == TimerKind::Repeat {
            //                     Some(())
            //                 } else {
            //                     None
            //                 })
            //                 .is_some()
            //                 || until.is_some())),
            //     "only Nethint timers can cause ts_inc == 0"
            // );

            // modify the network state to the time at ts + ts_inc
            let comp_flows = self.proceed(ts_inc);
            if !comp_flows.is_empty() {
                log::trace!(
                    "ts: {:?}, completed flows: {:?}",
                    self.ts.to_dura(),
                    comp_flows
                );
                break AppEventKind::FlowComplete(comp_flows);
            }
        }
    }
}

impl<'a> Executor<'a> for Simulator {
    fn run_with_trace(&mut self, trace: Trace) -> Trace {
        let app = Box::new(Replayer::new(trace));
        self.run_with_application(app)
    }

    fn run_one_step(&mut self, until: Option<Timestamp>) -> AppEvent {
        let ev = if self.groups.is_some() {
            self.run_one_step_grouped(until)
        } else {
            let app_event_kind = self.max_min_fairness(until);
            AppEvent::new(self.ts, app_event_kind)
        };
        if let Some(r) = self.recorder.as_mut() {
            let (kind, done) = match &ev.event {
                AppEventKind::FlowComplete(v) => (
                    0,
                    v.iter()
                        .map(|t| crate::record::Done {
                            token: t.flow.token,
                            start: t.ts,
                            dura: t.dura.unwrap_or(0),
                        })
                        .collect(),
                ),
                _ => (1, vec![]),
            };
            r.write(&crate::record::Call::Step { until, ts: ev.ts, kind, done });
        }
        ev
    }

    fn on_event(&mut self, event: Event) -> OnEventResult {
        let recs = match (&event, self.recorder.is_some()) {
            (Event::FlowArrive(recs), true) => Some(recs.iter().map(|r| (r.ts, r.flow.clone())).collect()),
            _ => None,
        };
        let res = self.on_event_inner(event);
        if let (Some(recs), Some(r)) = (recs, self.recorder.as_mut()) {
            let result = match &res {
                OnEventResult::Ok => crate::record::ArriveResult::Ok,
                OnEventResult::SimulationFinished => crate::record::ArriveResult::Finished,
                OnEventResult::Rollback(t) => crate::record::ArriveResult::Rollback(t.clone()),
            };
            r.write(&crate::record::Call::Arrive { recs, result });
        }
        res
    }


    fn run_with_application<T>(&mut self, mut app: Box<dyn Application<Output = T> + 'a>) -> T {
        macro_rules! app_event {
            ($kind:expr) => {{
                let kind = $kind;
                AppEvent::new(self.ts, kind)
            }};
        }

        let start = time::Instant::now();
        let mut events = app.on_event(app_event!(AppEventKind::AppStart));
        let mut new_events = Events::new();
        loop {
            let mut finished = false;
            events.reverse();
            log::trace!("simulator: events.len: {:?}", events.len());
            while let Some(event) = events.pop() {
                finished |= self.on_event(event) == OnEventResult::SimulationFinished;
            }

            if finished {
                break;
            }

            if !new_events.is_empty() {
                // NetHintResponse sent, new flows may arrive
                // must handle them first before computing max_min_fairness
                std::mem::swap(&mut events, &mut new_events);
                continue;
            }

            // 2. run max-min fairness to find the next completed flow
            let app_event_kind = self.max_min_fairness(None);

            // 3. nofity the application with this flow
            new_events.append(app.on_event(app_event!(app_event_kind)));
            std::mem::swap(&mut events, &mut new_events);
        }

        log::debug!("sim_time: {:?}", start.elapsed());
        // output
        app.answer()
    }
}

fn hash_vm_pair(f: &Flow) -> usize {
    let vsrc_id: usize = f
        .vsrc
        .as_ref()
        .unwrap()
        .strip_prefix("host_")
        .unwrap()
        .parse()
        .unwrap();
    let vdst_id: usize = f
        .vsrc
        .as_ref()
        .unwrap()
        .strip_prefix("host_")
        .unwrap()
        .parse()
        .unwrap();
    (vsrc_id << 32) | vdst_id
}

#[derive(Debug)]
pub(crate) enum FlowSet {
    Flat(Vec<FlowStateRef>),
    // src, dst -> vector of flows
    GroupByVmPair(HashMap<usize, Vec<FlowStateRef>>),
    GroupByTenant(HashMap<TenantId, Vec<FlowStateRef>>),
}

impl FlowSet {
    fn new(fairness: FairnessModel) -> FlowSet {
        match fairness {
            FairnessModel::PerFlowMaxMin => FlowSet::Flat(Vec::new()),
            FairnessModel::PerVmPairMaxMin => FlowSet::GroupByVmPair(HashMap::default()),
            FairnessModel::TenantFlowMaxMin => FlowSet::GroupByTenant(HashMap::default()),
        }
    }

    fn push(&mut self, fs: FlowStateRef) {
        match self {
            Self::Flat(v) => v.push(fs),
            Self::GroupByVmPair(m) => {
                // we can just unwrap here because it must have valid vsrc and vdst fields,
                // otherwise, it does not make sense to use PerVmPairMaxMin
                let key = hash_vm_pair(&fs.borrow().flow);
                m.entry(key).or_insert_with(Vec::new).push(fs);
            }
            Self::GroupByTenant(m) => {
                let key = fs
                    .borrow()
                    .flow
                    .tenant_id
                    .unwrap_or_else(|| panic!("flow: {:?}", fs.borrow().flow));
                m.entry(key).or_insert_with(Vec::new).push(fs);
            }
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::Flat(v) => v.is_empty(),
            Self::GroupByVmPair(m) => m.is_empty(),
            Self::GroupByTenant(m) => m.is_empty(),
        }
    }

    fn retain<F>(&mut self, f: F)
    where
        F: Clone + FnMut(&FlowStateRef) -> bool,
    {
        match self {
            Self::Flat(v) => v.retain(f),
            Self::GroupByVmPair(m) => {
                m.values_mut().for_each(|v| v.retain(f.clone()));
                m.retain(|_, v| !v.is_empty());
            }
            Self::GroupByTenant(m) => {
                m.values_mut().for_each(|v| v.retain(f.clone()));
                m.retain(|_, v| !v.is_empty());
            }
        }
    }

    pub(crate) fn iter(&self) -> FlowSetIter<'_> {
        match self {
            Self::Flat(v) => FlowSetIter::FlatIter(v.iter()),
            Self::GroupByVmPair(m) => {
                let mut iter1 = m.values();
                let iter2 = iter1.next().map(|v| v.iter());
                FlowSetIter::GroupByVmPairIter(iter1, iter2)
            }
            Self::GroupByTenant(m) => {
                let mut iter1 = m.values();
                let iter2 = iter1.next().map(|v| v.iter());
                FlowSetIter::GroupByTenantIter(iter1, iter2)
            }
        }
    }

    fn iter_mut(&mut self) -> FlowSetIterMut<'_> {
        match self {
            Self::Flat(v) => FlowSetIterMut::FlatIter(v.iter_mut()),
            Self::GroupByVmPair(m) => {
                let mut iter1 = m.values_mut();
                let iter2 = iter1.next().map(|v| v.iter_mut());
                FlowSetIterMut::GroupByVmPairIter(iter1, iter2)
            }
            Self::GroupByTenant(m) => {
                let mut iter1 = m.values_mut();
                let iter2 = iter1.next().map(|v| v.iter_mut());
                FlowSetIterMut::GroupByTenantIter(iter1, iter2)
            }
        }
    }
}

#[derive(Debug)]
pub(crate) enum FlowSetIter<'a> {
    FlatIter(std::slice::Iter<'a, FlowStateRef>),
    GroupByVmPairIter(
        HashMapValues<'a, usize, Vec<FlowStateRef>>,
        Option<std::slice::Iter<'a, FlowStateRef>>,
    ),
    GroupByTenantIter(
        HashMapValues<'a, TenantId, Vec<FlowStateRef>>,
        Option<std::slice::Iter<'a, FlowStateRef>>,
    ),
}

enum FlowSetIterMut<'a> {
    FlatIter(std::slice::IterMut<'a, FlowStateRef>),
    GroupByVmPairIter(
        HashMapValuesMut<'a, usize, Vec<FlowStateRef>>,
        Option<std::slice::IterMut<'a, FlowStateRef>>,
    ),
    GroupByTenantIter(
        HashMapValuesMut<'a, TenantId, Vec<FlowStateRef>>,
        Option<std::slice::IterMut<'a, FlowStateRef>>,
    ),
}

macro_rules! impl_groupped_iter {
    ($iter1:expr, $iter2:expr, $iter_func:ident) => {
        if $iter2.is_none() {
            None
        } else {
            match $iter2.as_mut().unwrap().next() {
                Some(ret) => Some(ret),
                None => {
                    *$iter2 = $iter1.next().map(|v| v.$iter_func());
                    if $iter2.is_none() {
                        None
                    } else {
                        $iter2.as_mut().unwrap().next()
                    }
                }
            }
        }
    };
}

macro_rules! impl_iter_for {
    ($name:ident, $item:ty, $iter_func:ident) => {
        impl<'a> Iterator for $name<'a> {
            type Item = $item;
            fn next(&mut self) -> Option<Self::Item> {
                match self {
                    Self::FlatIter(iter) => iter.next(),

                    Self::GroupByVmPairIter(iter1, iter2) => {
                        impl_groupped_iter!(iter1, iter2, $iter_func)
                    }

                    Self::GroupByTenantIter(iter1, iter2) => {
                        impl_groupped_iter!(iter1, iter2, $iter_func)
                    }
                }
            }
        }
    };
}

impl_iter_for!(FlowSetIter, &'a FlowStateRef, iter);
impl_iter_for!(FlowSetIterMut, &'a mut FlowStateRef, iter_mut);

use priority_queue::PriorityQueue;

#[derive(Default)]
struct NetState {
    resolve_route_time: time::Duration,
    fairness: FairnessModel,
    /// Which of the equal shortest paths each new flow takes.
    ecmp: EcmpRouting,

    /// buffered flows, flow.ts > sim.ts
    flow_bufs: PriorityQueue<Flow, Reverse<FlowStateRef>>,
    // emitted flows
    running_flows: Vec<FlowStateRef>,
    link_flows: HashMap<LinkIx, FlowSet>,
    loopback_flows: Vec<FlowStateRef>,

    // For rolling back, so these flows are not retired forever
    // The retired_flows should be monotonically increasing.
    retired_flows: Vec<FlowStateRef>,
}

impl NetState {
    fn update_flow_start_ts(&mut self, flow: &Flow, new_ts_ns: Timestamp) {
        let found = self.flow_bufs.change_priority_by(&flow, |Reverse(fs)| {
            let mut f = fs.borrow_mut();
            f.ts = f.ts.max(new_ts_ns);
        });
        assert!(found, "flow: {:?}", flow);
    }

    fn rollback_to(&mut self, sim_ts: Timestamp, past_ts: Timestamp) -> Vec<FlowStateRef> {
        let mut retired_to_running = Vec::new();
        // Revive retired flows, adding them back to running flows
        while let Some(fs) = self.retired_flows.last() {
            let f = fs.borrow();
            // This is a completed flow, so the speed_history must not be empty
            assert!(!f.speed_history.is_empty());
            // The last entry in the speed history is (end_time, 0.0).
            let last_entry = f.speed_history.last().unwrap();
            assert!(last_entry.speed == 0.0);
            let end_ts = last_entry.start;
            drop(f);
            // Ignore events at sub-microsecond level
            if past_ts < end_ts / 1000 * 1000 {
                // COMMENT(cjr): Only add to running_flows here because the code below will
                // handle the case where it should be further retired to flow_bufs.
                retired_to_running.push(Rc::clone(fs));
                self.retired_flows.pop();
            } else {
                // The complete time of retired_flows are always monotonically increasing
                // so we can early exit here.
                break;
            }
        }
        for fs in &retired_to_running {
            self.emit_flow(Rc::clone(fs));
        }
        // Then perform rollback to running flows
        let mut revived_flows = Vec::new();
        self.running_flows.retain(|fs| {
            let mut f = fs.borrow_mut();
            let mut last_ts = sim_ts;
            let mut reverted_bytes = 0.;
            log::trace!("ROLLING: {:?}", f.flow);
            // A flow's speed_history can be empty because this flow has just been ready and emitted
            while let Some(entry) = f.speed_history.last() {
                // entry0.start, entry1.start, ... entry_k.start, past_ts, entry_k+1.start, sim_ts
                log::trace!(
                    "ROLLING: {}, {}, {}, {}",
                    last_ts,
                    entry.start,
                    past_ts,
                    entry.speed
                );
                reverted_bytes +=
                    (last_ts - entry.start.max(past_ts)) as f64 * entry.speed / (8.0 * 1e9);
                last_ts = entry.start;
                if entry.start < past_ts {
                    break;
                }
                f.speed_history.pop();
            }

            // integer overflow is dangerous
            if reverted_bytes > f.bytes_sent {
                // the delta must be small enough
                assert!(
                    ((reverted_bytes - f.bytes_sent) as f64 / f.bytes_sent as f64) < 1e-6,
                    "reverted: {}, sent: {}",
                    reverted_bytes,
                    f.bytes_sent
                );
                reverted_bytes = f.bytes_sent;
            }
            f.bytes_sent -= reverted_bytes;
            if past_ts <= f.ts {
                assert!(
                    f.bytes_sent.abs() < 1e-10
                        || (f.bytes_sent as f64 / (f.bytes_sent + reverted_bytes) as f64) < 1e-6,
                    "f: {:?}, reverted_bytes: {}",
                    f,
                    reverted_bytes
                );
                assert!(f.speed_history.is_empty(), "f: {:?}", f);
                f.bytes_sent = 0.0;
                // This flow becomes an embryo, put it back to flow_bufs
                revived_flows.push(Rc::clone(fs));
            }
            past_ts > f.ts
        });

        // retire and filter link flows
        for (_, fs) in self.link_flows.iter_mut() {
            fs.retain(|f| past_ts > f.borrow().ts);
        }

        // retire all empty links
        self.link_flows.retain(|_, fs| !fs.is_empty());

        // retire and filter loopback_flows
        self.loopback_flows.retain(|f| past_ts > f.borrow().ts);

        // revive flows
        for fs in revived_flows {
            self.push_flow(fs, past_ts);
        }
        retired_to_running
    }

    fn emit_flow(&mut self, fs: FlowStateRef) {
        self.running_flows.push(Rc::clone(&fs));
        let fairness = self.fairness;
        for &l in &fs.borrow().route.path {
            self.link_flows
                .entry(l)
                .or_insert_with(|| FlowSet::new(fairness))
                .push(Rc::clone(&fs));
        }
        if fs.borrow().is_loopback() {
            self.loopback_flows.push(Rc::clone(&fs));
        }
    }

    fn add_flow(
        &mut self,
        r: TraceRecord,
        cluster: &Cluster,
        sim_ts: Timestamp,
        host_mapping: Option<&HostMapping>,
    ) {
        let fs = self.new_flow_state(r, cluster, host_mapping);
        self.push_flow(fs, sim_ts);
    }

    /// Resolve a new flow's route (host mapping, equal-cost path choice) into its state.
    fn new_flow_state(
        &mut self,
        mut r: TraceRecord,
        cluster: &Cluster,
        host_mapping: Option<&HostMapping>,
    ) -> FlowStateRef {
        let start = time::Instant::now();
        if let Some(host_mapping) = host_mapping {
            r.flow.src = host_mapping
                .get(&r.flow.src)
                .unwrap_or_else(|| {
                    panic!("Hostname {} not found in {:?}", r.flow.src, host_mapping)
                })
                .clone();
            r.flow.dst = host_mapping
                .get(&r.flow.dst)
                .unwrap_or_else(|| {
                    panic!("Hostname {} not found in {:?}", r.flow.dst, host_mapping)
                })
                .clone();
        };
        let (max_rate, route) = {
            // only the physical cluster is what we have, no virtualization
            let hint = RouteHint::VirtAddr(r.flow.vsrc.as_deref(), r.flow.vdst.as_deref());
            let max_rate = bandwidth::MAX;
            let path_hash = self
                .ecmp
                .next_path_hash(&r.flow.src, &r.flow.dst, r.flow.bytes);
            (
                max_rate,
                cluster.resolve_route_ecmp(&r.flow.src, &r.flow.dst, &hint, Some(path_hash)),
            )
        };

        // Mirrored copies (Flow::mirrors): their links join the route, repeated per copy crossing them.
        let mut route = route;
        if !r.flow.mirrors.is_empty() {
            let map = |h: &String| match host_mapping {
                Some(m) => m.get(h).unwrap_or_else(|| panic!("Hostname {} not found in {:?}", h, m)).clone(),
                None => h.clone(),
            };
            let hint = RouteHint::VirtAddr(None, None);
            for (ms, md) in r.flow.mirrors.clone() {
                let (ms, md) = (map(&ms), map(&md));
                let h = self.ecmp.next_path_hash(&ms, &md, r.flow.bytes);
                route.path.extend(cluster.resolve_route_ecmp(&ms, &md, &hint, Some(h)).path);
            }
        }
        self.resolve_route_time += start.elapsed();
        // Off by default; PHANTORA_LOG=info,netsim::ecmp=debug lists each flow's top switch.
        if log::log_enabled!(target: "netsim::ecmp", log::Level::Debug) {
            let top = route
                .path
                .iter()
                .map(|&l| cluster.get_target(l))
                .min_by_key(|&n| cluster[n].depth)
                .map_or("-", |n| cluster[n].name.as_str());
            log::debug!(
                target: "netsim::ecmp",
                "flow {}->{} {} B start {} ns via {}",
                r.flow.src,
                r.flow.dst,
                r.flow.bytes,
                r.ts,
                top
            );
        }
        FlowState::new(r.ts, r.flow, max_rate, route)
    }

    /// Add flow to a buffer of ready flows (`flow_bufs`) or emit the flow immediately
    fn push_flow(&mut self, fs: FlowStateRef, sim_ts: Timestamp) {
        let flow_start_ts = fs.borrow().ts;
        if flow_start_ts > sim_ts {
            // add to buffered flows
            let flow = fs.borrow().flow.clone();
            self.flow_bufs.push(flow, Reverse(fs));
        } else {
            // add to current flow states, an invereted index
            self.emit_flow(fs);
        }
    }

    fn emit_ready_flows(&mut self, sim_ts: Timestamp) {
        while let Some((_, f)) = self.flow_bufs.peek() {
            let f = Rc::clone(&f.0);
            if sim_ts < f.borrow().ts {
                break;
            }
            self.flow_bufs.pop();
            assert_eq!(sim_ts, f.borrow().ts);
            self.emit_flow(f);
        }
    }

    fn complete_flows(&mut self, sim_ts: Timestamp, ts_inc: Duration) -> Vec<TraceRecord> {
        log::trace!(
            "complete_flows: sim_ts: {:?}, ts_inc: {:?}",
            sim_ts.to_dura(),
            ts_inc.to_dura()
        );
        let mut comp_flows = Vec::new();

        self.running_flows.iter().for_each(|fs| {
            let mut f = fs.borrow_mut();
            let speed = f.speed;
            f.speed_history.push(SpeedHistoryEntry::new(sim_ts, speed));
            assert!(
                f.speed <= f.max_rate.val() as f64 + 10.0,
                "flowstate: {:?}",
                f
            );
            // let delta = (speed / 1e9 * ts_inc as f64).round() as usize / 8;
            let delta = (speed / 1e9 * ts_inc as f64) / 8.0;
            f.bytes_sent += delta;

            if f.completed() {
                // log::debug!("ts: {}, comp f: {:?}", sim_ts + ts_inc, f);
                comp_flows.push(TraceRecord::new(
                    f.ts,
                    f.flow.clone(),
                    Some(sim_ts + ts_inc - f.ts),
                ));
                // Also add it to the retired flows
                self.retired_flows.push(Rc::clone(fs));
                // Add a termination entry
                f.speed_history
                    .push(SpeedHistoryEntry::new(sim_ts + ts_inc, 0.));
            }
        });

        // Nothing completed: the filters below would remove nothing (and keep every order).
        if comp_flows.is_empty() {
            return comp_flows;
        }
        self.running_flows.retain(|f| !f.borrow().completed());

        // finish and filter link flows
        for (_, fs) in self.link_flows.iter_mut() {
            fs.retain(|f| !f.borrow().completed());
        }

        // filter all empty links
        self.link_flows.retain(|_, fs| !fs.is_empty());

        // finish and filter loopback_flows
        self.loopback_flows.retain(|f| !f.borrow().completed());

        comp_flows
    }
}

type FlowStateRef = Rc<RefCell<FlowState>>;

#[derive(Debug, Clone, Copy, PartialEq)]
struct SpeedHistoryEntry {
    start: Timestamp,
    speed: f64,
}

impl SpeedHistoryEntry {
    fn new(start: Timestamp, speed: f64) -> Self {
        SpeedHistoryEntry { start, speed }
    }
}

/// A running flow
#[derive(Debug)]
pub(crate) struct FlowState {
    /// flow start time, could be greater than sim_ts, read only
    ts: Timestamp,
    /// read only flow property
    pub(crate) flow: Flow,
    /// maximal rate of this flow. Some flows are rate limited while others are limited by the host's speed
    max_rate: Bandwidth,
    /// below are states, mutated by the simulator
    ///
    /// upper bound to decide if a flow should converge
    speed_bound: f64,
    converged: bool,
    bytes_sent: f64,
    speed: f64, // bits/s
    pub(crate) route: Route,

    /// For rolling back
    speed_history: Vec<SpeedHistoryEntry>,
}

impl FlowState {
    fn new(ts: Timestamp, flow: Flow, max_rate: Bandwidth, route: Route) -> FlowStateRef {
        Rc::new(RefCell::new(FlowState {
            ts,
            flow,
            max_rate,
            speed_bound: 0.0,
            converged: false,
            bytes_sent: 0.0,
            speed: 0.0,
            route,
            speed_history: Vec::new(),
        }))
    }

    fn time_to_complete(&self) -> Duration {
        assert!(
            self.speed > 0.0,
            "speed: {}, speed_bound: {}",
            self.speed,
            self.speed_bound
        );
        let time_sec = (self.flow.bytes as f64 - self.bytes_sent) as f64 * 8.0 / self.speed;
        (time_sec * 1e9).ceil() as Duration
    }

    fn completed(&self) -> bool {
        // TODO(cjr): check the precision of this condition
        // self.bytes_sent >= self.flow.bytes
        self.bytes_sent >= self.flow.bytes as f64 || self.time_to_complete() == 0
    }

    fn is_loopback(&self) -> bool {
        self.route.path.is_empty()
    }
}

impl std::cmp::PartialEq for FlowState {
    fn eq(&self, other: &Self) -> bool {
        self.ts == other.ts
    }
}

impl Eq for FlowState {}

impl std::cmp::PartialOrd for FlowState {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.ts.partial_cmp(&other.ts)
    }
}

impl std::cmp::Ord for FlowState {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.ts.cmp(&other.ts)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
pub struct TimerId(pub usize);

impl TimerId {
    pub fn new() -> TimerId {
        TimerId(TIMER_ID.fetch_add(1, std::sync::atomic::Ordering::SeqCst))
    }
}

impl From<usize> for TimerId {
    fn from(val: usize) -> TimerId {
        TimerId(val)
    }
}

impl From<TimerId> for usize {
    fn from(val: TimerId) -> usize {
        val.0
    }
}

#[derive(Debug, Clone)]
pub enum Event {
    /// Application notifies the simulator with the arrival of a set of flows.
    FlowArrive(Vec<TraceRecord>),
    /// The application has completed all flows and has no more flows to send. This event should
    /// appear after certain FlowComplete event.
    AppFinish,
    /// A Timer event is registered by Application. It notifies the application after duration ns.
    /// Token is used to identify the timer.
    // RegisterTimer(Duration, Option<Token>, TimerId),
    AdapterRegisterTimer(Duration, Option<Token>, TimerId),
    /// This kind of events only faces to the user apps, and it will be
    /// translated into and from `AdapterRegisterTimer`.
    UserRegisterTimer(Duration, Option<Token>),
}

/// Iterator of Event
#[derive(Debug, Clone, Default)]
pub struct Events(SmallVec<[Event; 8]>);

impl Events {
    pub fn new() -> Self {
        Default::default()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn last(&self) -> Option<&Event> {
        self.0.last()
    }

    pub fn add(&mut self, e: Event) {
        self.0.push(e);
    }

    pub fn append(&mut self, mut e: Events) {
        self.0.append(&mut e.0);
    }

    pub fn reverse(&mut self) {
        self.0.reverse();
    }

    pub fn pop(&mut self) -> Option<Event> {
        self.0.pop()
    }
}

impl IntoIterator for Events {
    type Item = Event;
    type IntoIter = smallvec::IntoIter<[Self::Item; 8]>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl std::iter::FromIterator<Event> for Events {
    fn from_iter<T: IntoIterator<Item = Event>>(iter: T) -> Self {
        Events(iter.into_iter().collect())
    }
}

impl From<Event> for Events {
    fn from(e: Event) -> Self {
        Events(smallvec![e])
    }
}

#[cfg(test)]
mod ecmp_tests {
    use super::{ecmp_path_hash, EcmpRouting};
    use crate::architecture::build_twolayer_multipath_cluster;
    use crate::bandwidth::BandwidthTrait;
    use crate::cluster::{Cluster, Route, RouteHint, Topology};

    const NO_HINT: RouteHint<'static> = RouteHint::VirtAddr(None, None);

    fn cluster(nspines: usize, nracks: usize) -> Cluster {
        build_twolayer_multipath_cluster(nspines, nracks, 2, 100.gbps(), 100.gbps())
    }

    fn names(c: &Cluster, r: &Route) -> Vec<String> {
        let mut v = vec![c[r.from].name.clone()];
        v.extend(r.path.iter().map(|&l| c[c.get_target(l)].name.clone()));
        v
    }

    /// The spine a route crosses, checking it is a valid shortest path on the way.
    fn spine_of(c: &Cluster, r: &Route) -> Option<String> {
        for w in r.path.windows(2) {
            assert_eq!(c.get_target(w[0]), c.get_source(w[1]), "route is not a chain");
        }
        assert_eq!(c.get_source(r.path[0]), r.from);
        assert_eq!(c.get_target(*r.path.last().unwrap()), r.to);
        let ns = names(c, r);
        let spines: Vec<_> = ns.iter().filter(|n| n.starts_with("spine_")).cloned().collect();
        assert!(spines.len() <= 1, "more than one spine on {:?}", ns);
        assert!(r.path.len() <= 4, "not a shortest path: {:?}", ns);
        spines.into_iter().next()
    }

    #[test]
    fn spreads_evenly_over_spines() {
        for nspines in [2usize, 4] {
            let c = cluster(nspines, 4);
            let mut ecmp = EcmpRouting::new(0);
            let mut counts = vec![0usize; nspines];
            let n = 20_000;
            for i in 0..n {
                // a mix of repeated sizes and pairs, as a training step produces
                let (src, dst) = [("host_0", "host_2"), ("host_3", "host_6"), ("host_7", "host_1")][i % 3];
                let bytes = [1 << 20, 4 << 20, 123_456][i % 7 % 3];
                let h = ecmp.next_path_hash(src, dst, bytes);
                let r = c.resolve_route_ecmp(src, dst, &NO_HINT, Some(h));
                let s = spine_of(&c, &r).expect("racks differ: must cross a spine");
                counts[s.trim_start_matches("spine_").parse::<usize>().unwrap()] += 1;
            }
            let expect = n as f64 / nspines as f64;
            for (k, &cnt) in counts.iter().enumerate() {
                // binomial sd at n=20000 is <= 71 flows; allow 5% of the mean
                assert!(
                    (cnt as f64 - expect).abs() < 0.05 * expect,
                    "{nspines} spines: spine {k} got {cnt} of {n} flows ({counts:?})"
                );
            }
        }
    }

    #[test]
    fn same_inputs_same_routes() {
        let c = cluster(2, 4);
        let run = |seed: u64| -> Vec<Vec<String>> {
            let mut ecmp = EcmpRouting::new(seed);
            (0..200)
                .map(|i| {
                    let bytes = 1000 * (i % 5 + 1);
                    let h = ecmp.next_path_hash("host_1", "host_5", bytes);
                    names(&c, &c.resolve_route_ecmp("host_1", "host_5", &NO_HINT, Some(h)))
                })
                .collect()
        };
        assert_eq!(run(0), run(0));
        assert_eq!(run(7), run(7));
        assert_ne!(run(0), run(7), "the seed changes the choice");
        // The hash is a fixed function of its inputs (no hidden state)...
        assert_eq!(
            ecmp_path_hash(0, "host_1", "host_5", 4096, 3),
            ecmp_path_hash(0, "host_1", "host_5", 4096, 3)
        );
        // ...and the n-th flow of one (src, dst, size) does not depend on flows of other
        // sizes or pairs added in between.
        let mut a = EcmpRouting::new(0);
        let mut b = EcmpRouting::new(0);
        let a0 = a.next_path_hash("host_0", "host_2", 64);
        b.next_path_hash("host_0", "host_2", 128);
        b.next_path_hash("host_4", "host_2", 64);
        assert_eq!(a0, b.next_path_hash("host_0", "host_2", 64));
        assert_eq!(a.next_path_hash("host_0", "host_2", 64), b.next_path_hash("host_0", "host_2", 64));
    }

    #[test]
    fn single_shortest_path_is_unchanged() {
        // one spine: every hash gives the old (first-parent) route
        let one = cluster(1, 4);
        // two spines but both hosts in one rack: the route turns at the rack switch
        let two = cluster(2, 4);
        for h in (0..500u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)) {
            for (src, dst) in [("host_0", "host_2"), ("host_5", "host_1"), ("host_6", "host_6")] {
                assert_eq!(
                    one.resolve_route_ecmp(src, dst, &NO_HINT, Some(h)).path,
                    one.resolve_route(src, dst, &NO_HINT).path
                );
            }
            for (src, dst) in [("host_0", "host_1"), ("host_7", "host_6"), ("host_3", "host_3")] {
                let r = two.resolve_route_ecmp(src, dst, &NO_HINT, Some(h));
                assert_eq!(r.path, two.resolve_route(src, dst, &NO_HINT).path);
                if src != dst {
                    assert_eq!(spine_of(&two, &r), None);
                }
            }
        }
        // no hash: the old route, on the first spine
        let r = two.resolve_route_ecmp("host_0", "host_2", &NO_HINT, None);
        assert_eq!(r.path, two.resolve_route("host_0", "host_2", &NO_HINT).path);
        assert_eq!(spine_of(&two, &r).as_deref(), Some("spine_0"));
    }
}

impl Simulator {
    #[inline]
    fn on_event_inner(&mut self, event: Event) -> OnEventResult {
        log::trace!("simulator: on event {:?}", event);
        match event {
            Event::FlowArrive(recs) if self.groups.is_some() => {
                assert!(!recs.is_empty(), "No flow arrives.");
                return self.arrive_grouped(recs);
            }
            Event::FlowArrive(recs) => {
                assert!(!recs.is_empty(), "No flow arrives.");
                // 1. find path for each flow and add to current net state
                for r in &recs {
                    let _t = crate::prof::time(crate::prof::K::NsAddFlow);
                    self.state.add_flow(
                        r.clone(),
                        &self.cluster,
                        self.ts,
                        self.host_mapping.as_ref(),
                    );
                }
                let min_ts = recs.iter().map(|r| r.ts).min().unwrap_or(self.ts);
                if min_ts < self.ts / 1000 * 1000 {
                    let t_rb = crate::prof::time(crate::prof::K::NsRollback);
                    let affected_flows = self.state.rollback_to(self.ts, min_ts);
                    drop(t_rb);
                    self.ts = min_ts;
                    // Only the tokens: copying each revived Flow (with its host names) cost an
                    // allocation per flow, hundreds per rollback.
                    let ret = affected_flows.iter().map(|fs| fs.borrow().flow.token).collect();
                    return OnEventResult::Rollback(ret);
                }
            }
            Event::AppFinish => {
                return OnEventResult::SimulationFinished;
            }
            Event::AdapterRegisterTimer(after_dura, token, timer_id) => {
                self.register_once(self.ts + after_dura, token, Some(timer_id));
            }
            Event::UserRegisterTimer(after_dura, token) => {
                // panic!("currently we do not support user app directly register this
                //         kind of timer, considering save and restore the token
                //         just like stored_flow_token");
                self.register_once(self.ts + after_dura, token, None);
            }
        }
        OnEventResult::Ok
    }
}

// ------------------------------------------------------------------ groups ---
//
// Flows split into groups that share no links, each with its own clock. Max-min rates only
// couple flows that share a link (directly or through other flows), so a group's flows evolve
// independently of every other group. A flow that arrives in a group's past rolls back that
// group only; the other groups keep what they computed. A flow whose links belong to several
// groups merges them (all rolled back to a common time first). Groups whose flows are all
// gone (completed before the horizon, so they can never be revived) are freed, and their links
// go back to no group. The scheduler always steps the group with the earliest next event, and
// returns completions in global time order, batched across groups at the same nanosecond, as
// the single-group model does. Off with PHANTORA_NETSIM_GROUPS=0.

struct Group {
    ts: Timestamp,
    state: NetState,
    links: Vec<LinkIx>,
    version: u64,
}

impl Group {
    fn is_idle(&self) -> bool {
        self.state.running_flows.is_empty() && self.state.flow_bufs.is_empty()
    }
    fn n_flows(&self) -> usize {
        self.state.running_flows.len() + self.state.flow_bufs.len() + self.state.retired_flows.len()
    }
}

fn end_ts_of(f: &FlowStateRef) -> Timestamp {
    f.borrow().speed_history.last().map(|e| e.start).unwrap_or(0)
}

#[derive(Default)]
pub struct GroupStats {
    pub created: u64,
    pub merged: u64,
    pub freed: u64,
    pub rollbacks: u64,
    pub revived: u64,
    pub max_live: u64,
    pub max_flows_in_group: u64,
    pub ignored_updates: u64,
    pub horizon_violations: u64,
    pub retired_collected: u64,
}

#[derive(Default)]
struct Groups {
    /// Resolves routes and keeps the equal-cost path counters (global, as before).
    router: NetState,
    slots: Vec<Option<Group>>,
    free: Vec<usize>,
    live: u64,
    link_owner: FnvHashMap<LinkIx, usize>,
    heap: BinaryHeap<Reverse<(Timestamp, usize, u64)>>,
    horizon: Timestamp,
    last_collect: Timestamp,
    stats: GroupStats,
}

impl Groups {
    fn g(&mut self, gid: usize) -> &mut Group {
        self.slots[gid].as_mut().unwrap()
    }

    fn new_group(&mut self, ts: Timestamp) -> usize {
        let group = Group { ts, state: NetState::default(), links: Vec::new(), version: 0 };
        self.stats.created += 1;
        self.live += 1;
        self.stats.max_live = self.stats.max_live.max(self.live);
        match self.free.pop() {
            Some(i) => {
                self.slots[i] = Some(group);
                i
            }
            None => {
                self.slots.push(Some(group));
                self.slots.len() - 1
            }
        }
    }

    fn own_links(&mut self, gid: usize, links: &[LinkIx]) {
        for &l in links {
            if !self.link_owner.contains_key(&l) {
                self.link_owner.insert(l, gid);
                self.g(gid).links.push(l);
            }
        }
    }

    /// Recompute the group's rates and its next event, and queue it.
    fn refresh(&mut self, gid: usize, setting: &SimulatorSetting, cluster: &Cluster) {
        let g = self.slots[gid].as_mut().unwrap();
        g.version += 1;
        let n = g.n_flows() as u64;
        self.stats.max_flows_in_group = self.stats.max_flows_in_group.max(n);
        if g.is_idle() {
            return;
        }
        Simulator::converge_state(&mut g.state, setting, cluster);
        let ts = g.ts;
        let first_complete = g
            .state
            .running_flows
            .iter()
            .map(|f| f.borrow().time_to_complete() + ts)
            .min();
        let first_ready = g.state.flow_bufs.peek().map(|(_, fs)| fs.0.borrow().ts);
        let next = first_complete.into_iter().chain(first_ready).min().unwrap();
        self.heap.push(Reverse((next, gid, g.version)));
    }

    fn peek_valid(&mut self) -> Option<(Timestamp, usize)> {
        while let Some(&Reverse((t, gid, v))) = self.heap.peek() {
            match &self.slots[gid] {
                Some(g) if g.version == v => return Some((t, gid)),
                _ => {
                    self.heap.pop();
                }
            }
        }
        None
    }

    /// Step a group to `t` (its next event): complete flows, start ready ones.
    fn advance(&mut self, gid: usize, t: Timestamp, setting: &SimulatorSetting, cluster: &Cluster) -> Vec<TraceRecord> {
        let g = self.g(gid);
        let inc = t - g.ts;
        let tc = crate::prof::time(crate::prof::K::NsCompleteFlows);
        let comps = g.state.complete_flows(g.ts, inc);
        drop(tc);
        g.ts = t;
        let te = crate::prof::time(crate::prof::K::NsEmitReady);
        g.state.emit_ready_flows(t);
        drop(te);
        self.refresh(gid, setting, cluster);
        comps
    }

    /// Roll a group back to `past`; returns the tokens of the completed flows it revived.
    fn rollback(&mut self, gid: usize, past: Timestamp, out: &mut Vec<Option<Token>>) {
        let g = self.g(gid);
        let _t = crate::prof::time(crate::prof::K::NsRollback);
        let revived = g.state.rollback_to(g.ts, past);
        g.ts = past;
        self.stats.rollbacks += 1;
        self.stats.revived += revived.len() as u64;
        out.extend(revived.iter().map(|fs| fs.borrow().flow.token));
    }

    /// Move everything of group `src` into group `dst` (both at the same clock).
    fn absorb(&mut self, dst: usize, src: usize) {
        let s = self.slots[src].take().unwrap();
        self.free.push(src);
        self.live -= 1;
        self.stats.merged += 1;
        for &l in &s.links {
            self.link_owner.insert(l, dst);
        }
        let d = self.g(dst);
        debug_assert_eq!(d.ts, s.ts);
        d.links.extend(s.links);
        let ss = s.state;
        d.state.running_flows.extend(ss.running_flows);
        for (l, fs) in ss.link_flows {
            let prev = d.state.link_flows.insert(l, fs);
            debug_assert!(prev.is_none(), "groups share a link");
        }
        d.state.loopback_flows.extend(ss.loopback_flows);
        for (flow, fs) in ss.flow_bufs.into_iter() {
            d.state.flow_bufs.push(flow, fs);
        }
        // Both retired lists are in completion order; keep the merged one so (rollback relies on it).
        let a = std::mem::take(&mut d.state.retired_flows);
        let b = ss.retired_flows;
        let mut merged = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            if end_ts_of(&a[i]) <= end_ts_of(&b[j]) {
                merged.push(Rc::clone(&a[i]));
                i += 1;
            } else {
                merged.push(Rc::clone(&b[j]));
                j += 1;
            }
        }
        merged.extend(a[i..].iter().cloned());
        merged.extend(b[j..].iter().cloned());
        d.state.retired_flows = merged;
    }

    /// Drop completed flows that ended at or before the horizon (no flow can start before it,
    /// so they can never be revived), and free groups left with nothing.
    fn collect(&mut self) {
        let h = self.horizon;
        for gid in 0..self.slots.len() {
            let Some(g) = self.slots[gid].as_mut() else { continue };
            let keep_from = g.state.retired_flows.partition_point(|f| end_ts_of(f) <= h);
            if keep_from > 0 {
                g.state.retired_flows.drain(..keep_from);
                self.stats.retired_collected += keep_from as u64;
            }
            if g.is_idle() && g.state.retired_flows.is_empty() {
                let g = self.slots[gid].take().unwrap();
                for l in g.links {
                    self.link_owner.remove(&l);
                }
                self.free.push(gid);
                self.live -= 1;
                self.stats.freed += 1;
            }
        }
    }
}

impl Simulator {
    /// Whether this model runs with groups (see the comment above `Group`).
    pub fn grouped(&self) -> bool {
        self.groups.is_some()
    }

    pub fn group_stats(&self) -> Option<&GroupStats> {
        self.groups.as_ref().map(|g| &g.stats)
    }

    /// The earliest time any future flow can start (ns), from the server: completed flows that
    /// ended before it are dropped. Used only with groups.
    pub fn set_horizon(&mut self, h: Timestamp) {
        if let Some(r) = self.recorder.as_mut() {
            r.write(&crate::record::Call::Horizon { ts: h });
        }
        let Some(gr) = self.groups.as_mut() else { return };
        gr.horizon = h;
        // Every millisecond of simulated time is often enough to keep groups and memory small.
        if h >= gr.last_collect + 1_000_000 {
            gr.last_collect = h;
            gr.collect();
        }
    }

    fn arrive_grouped(&mut self, recs: Vec<TraceRecord>) -> OnEventResult {
        let Simulator { groups, cluster, setting, host_mapping, ts, .. } = self;
        let gr = groups.as_mut().unwrap();
        let mut revived = Vec::new();
        let mut rolled_to: Option<Timestamp> = None;
        for r in recs {
            let t = r.ts;
            if t < gr.horizon {
                gr.stats.horizon_violations += 1;
            }
            let _ta = crate::prof::time(crate::prof::K::NsAddFlow);
            let fs = gr.router.new_flow_state(r, cluster, host_mapping.as_ref());
            drop(_ta);
            let links = fs.borrow().route.path.clone();
            let mut gids: Vec<usize> = links.iter().filter_map(|l| gr.link_owner.get(l).copied()).collect();
            gids.sort_unstable();
            gids.dedup();
            let gid = match gids.len() {
                0 => {
                    // As the single-group model: start at the current time, or roll back to the
                    // flow's start if that is more than a microsecond in the past.
                    let clock = if t < *ts / 1000 * 1000 { t } else { *ts };
                    let gid = gr.new_group(clock);
                    gr.g(gid).state.push_flow(fs, clock);
                    gid
                }
                1 => {
                    let gid = gids[0];
                    let g = gr.g(gid);
                    let clock = g.ts;
                    g.state.push_flow(fs, clock);
                    if t < clock / 1000 * 1000 {
                        gr.rollback(gid, t, &mut revived);
                        rolled_to = Some(rolled_to.map_or(t, |x: Timestamp| x.min(t)));
                    }
                    gid
                }
                _ => {
                    let m = gids.iter().map(|&g| gr.slots[g].as_ref().unwrap().ts).min().unwrap().min(t);
                    for &g in &gids {
                        if gr.slots[g].as_ref().unwrap().ts > m {
                            gr.rollback(g, m, &mut revived);
                            rolled_to = Some(rolled_to.map_or(m, |x: Timestamp| x.min(m)));
                        }
                    }
                    let dst = *gids.iter().max_by_key(|&&g| gr.slots[g].as_ref().unwrap().n_flows()).unwrap();
                    for &g in &gids {
                        if g != dst {
                            gr.absorb(dst, g);
                        }
                    }
                    gr.g(dst).state.push_flow(fs, m);
                    dst
                }
            };
            gr.own_links(gid, &links);
            gr.refresh(gid, setting, cluster);
        }
        match rolled_to {
            Some(t) => {
                *ts = (*ts).min(t);
                OnEventResult::Rollback(revived)
            }
            None => OnEventResult::Ok,
        }
    }

    fn run_one_step_grouped(&mut self, until: Option<Timestamp>) -> AppEvent {
        let Simulator { groups, cluster, setting, ts, .. } = self;
        let gr = groups.as_mut().unwrap();
        loop {
            drop(crate::prof::time(crate::prof::K::NsLoopIter));
            let Some((t, gid)) = gr.peek_valid() else {
                return AppEvent::new(*ts, AppEventKind::FlowComplete(vec![]));
            };
            if let Some(u) = until {
                if t >= u {
                    *ts = u;
                    return AppEvent::new(u, AppEventKind::FlowComplete(vec![]));
                }
            }
            gr.heap.pop();
            let mut comps = gr.advance(gid, t, setting, cluster);
            // Everything else that happens at the same nanosecond, in one batch.
            while let Some((t2, g2)) = gr.peek_valid() {
                if t2 != t {
                    break;
                }
                gr.heap.pop();
                comps.extend(gr.advance(g2, t2, setting, cluster));
            }
            *ts = t;
            if !comps.is_empty() {
                return AppEvent::new(t, AppEventKind::FlowComplete(comps));
            }
        }
    }

    fn update_flow_start_ts_grouped(&mut self, flow: &Flow, new_ts_ns: Timestamp) {
        let Simulator { groups, cluster, setting, .. } = self;
        let gr = groups.as_mut().unwrap();
        for gid in 0..gr.slots.len() {
            let found = match gr.slots[gid].as_ref() {
                Some(g) => g.state.flow_bufs.get(flow).is_some(),
                None => false,
            };
            if found {
                gr.g(gid).state.update_flow_start_ts(flow, new_ts_ns);
                gr.refresh(gid, setting, cluster);
                return;
            }
        }
        // Already started in its group: today's model cannot move it either (it expects the
        // flow to be pending); count it so runs can show it does not happen.
        gr.stats.ignored_updates += 1;
    }
}
