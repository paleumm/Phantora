//! Flow bundles (Flow::mirrors, virtual data parallel): one flow standing for identical copies of
//! itself between other hosts must finish exactly when the separate copies would.
use netsim::bandwidth::BandwidthTrait;
use netsim::cluster::{Cluster, Node, NodeType};
use netsim::simulator::{Executor, Simulator};
use netsim::{Flow, Trace, TraceRecord};

/// h1, h2 under rack switch s1; h3, h4 under s2; racks joined by `uplink`; hosts at 100 Gbit/s.
fn two_racks(uplink: f64) -> Cluster {
    let nodes = vec![("h1", 3), ("h2", 3), ("h3", 3), ("h4", 3), ("s1", 2), ("s2", 2), ("top", 1)]
        .into_iter()
        .map(|(n, d)| Node::new(n, d, if d == 3 { NodeType::Host } else { NodeType::Switch }))
        .collect();
    let mut c = Cluster::from_nodes(nodes);
    for (child, parent, bw) in [
        ("h1", "s1", 100.gbps()),
        ("h2", "s1", 100.gbps()),
        ("h3", "s2", 100.gbps()),
        ("h4", "s2", 100.gbps()),
        ("s1", "top", uplink.gbps()),
        ("s2", "top", uplink.gbps()),
    ] {
        c.add_link_by_name(parent, child, bw);
    }
    c
}

fn run(c: Cluster, flows: Vec<Flow>) -> Vec<u64> {
    let mut trace = Trace::new();
    for f in flows {
        trace.add_record(TraceRecord::new(0, f, None));
    }
    let out = Simulator::new(c).run_with_trace(trace);
    out.recs.iter().map(|r| r.dura.unwrap()).collect()
}

fn bundle(bytes: usize, src: &str, dst: &str, mirrors: &[(&str, &str)]) -> Flow {
    let mut f = Flow::new(bytes, src, dst, None);
    f.mirrors = mirrors.iter().map(|(s, d)| (s.to_string(), d.to_string())).collect();
    f
}

#[test]
fn bundle_on_a_shared_uplink_matches_separate_copies() {
    // both copies cross the 10 Gbit/s rack uplink: 5 Gbit/s each
    let separate = run(
        two_racks(10.0),
        vec![Flow::new(1_000_000, "h1", "h3", None), Flow::new(1_000_000, "h2", "h4", None)],
    );
    assert_eq!(separate, vec![1_600_000, 1_600_000]);
    let bundled = run(two_racks(10.0), vec![bundle(1_000_000, "h1", "h3", &[("h2", "h4")])]);
    assert_eq!(bundled, vec![1_600_000]);
}

#[test]
fn bundle_on_disjoint_paths_runs_at_host_speed() {
    // copies inside their own racks share no link: each at 100 Gbit/s
    let separate = run(
        two_racks(10.0),
        vec![Flow::new(1_000_000, "h1", "h2", None), Flow::new(1_000_000, "h3", "h4", None)],
    );
    let bundled = run(two_racks(10.0), vec![bundle(1_000_000, "h1", "h2", &[("h3", "h4")])]);
    assert_eq!(separate, vec![80_000, 80_000]);
    assert_eq!(bundled, vec![80_000]);
}

#[test]
fn ring_bundle_matches_separate_ring_hops() {
    // a 4-member ring h1 -> h2 -> h3 -> h4 -> h1: two hops cross the uplink (h2->h3, h4->h1),
    // one in each direction, so the uplink carries one hop per direction; all hops then run at
    // the host speed limit unless the uplink is slower
    let hops = [("h1", "h2"), ("h2", "h3"), ("h3", "h4"), ("h4", "h1")];
    for uplink in [10.0, 1000.0] {
        let separate = run(two_racks(uplink), hops.iter().map(|(s, d)| Flow::new(1_000_000, s, d, None)).collect());
        // separate hops on an asymmetric topology do not all get equal rates; the bundle gives
        // every hop the bottleneck rate, which is what the slowest hop (the one that ends the
        // collective) gets
        let bundled = run(two_racks(uplink), vec![bundle(1_000_000, "h1", "h2", &hops[1..])]);
        assert_eq!(bundled, vec![*separate.iter().max().unwrap()], "uplink {uplink}");
    }
}
