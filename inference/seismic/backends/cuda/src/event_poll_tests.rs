//! Regression for `MAGNITUDE_EVENT_POLL_US` (RTX 5080 serving patch): with speculative decoding the host waits on a
//! completion event at every draft/verify boundary, and the executor's completion events are
//! `CU_EVENT_BLOCKING_SYNC`, so `cuEventSynchronize` sleeps the thread until the driver wakes it (on an RTX 5080
//! with Muse Glimmer 1.5 + DFlash2: ~3 ms of GPU idle twice per round). With the variable set to 0 the wait spins
//! on `cuEventQuery` and notices the completion within microseconds.
//!
//! Upstream-compatible: it waits through the public `Event::synchronize` only, and the variable is read once per
//! process, so each mode runs in a child process of this test binary. Before the patch the variable is ignored, both
//! children block, and the test fails. Hosts without a CUDA device or NVRTC run nothing.
use crate::driver::{load_module, Event, Stream};
use std::ffi::c_void;
use std::process::Command;

const CHILD: &str = "SEISMIC_CUDA_EVENT_POLL_CHILD";

/// Median host wake latency (us) after a ~1 ms kernel, waiting with `Event::synchronize` on a blocking-sync event:
/// the host's wait end minus the GPU's own elapsed time of the kernel, 40 waits after 5 warm-ups.
fn wake_latency_us() -> Option<f64> {
    let (_exclusive, opened) = crate::test_device()?;
    let context = opened.service.context().clone();
    let driver = context.driver.clone();
    let ordinal = context.ordinal();
    let architecture = driver.attribute(75, ordinal).ok()? as u32 * 10 + driver.attribute(76, ordinal).ok()? as u32;
    let source = "extern \"C\" __global__ void hold(long long cycles) { \
                  long long start = clock64(); while (clock64() - start < cycles) {} }";
    let cubin = crate::nvrtc::compile_cubin_named(source, "hold.cu", architecture, &[]).ok()?;
    let (_module, functions) = load_module(&context, &cubin.image, &["hold"]).ok()?;
    let stream = Stream::new(&context).unwrap();
    let mut cycles: i64 = driver.attribute(13, ordinal).unwrap() as i64; // clock rate in kHz: ~1 ms of cycles
    let completion = Event::blocking_sync_only(&context).unwrap();
    let (start, end) = (Event::stamp(&context).unwrap(), Event::stamp(&context).unwrap());
    let mut wake = || -> f64 {
        let _current = context.enter().unwrap();
        let host = std::time::Instant::now();
        start.record(&stream).unwrap();
        let mut parameters = [&mut cycles as *mut i64 as *mut c_void];
        let status = unsafe {
            context.enqueue().launch(false, functions[0], [1, 1, 1], [1, 1, 1], 0, stream.raw(),
                                     parameters.as_mut_ptr(), std::ptr::null_mut())
        };
        driver.check(status, "launch").unwrap();
        end.record(&stream).unwrap();
        completion.record(&stream).unwrap();
        completion.synchronize().unwrap();
        host.elapsed().as_nanos() as f64 - Event::elapsed_ns(&start, &end).unwrap()
    };
    (0..5).for_each(|_| {
        wake();
    });
    let mut samples: Vec<f64> = (0..40).map(|_| wake()).collect();
    samples.sort_by(f64::total_cmp);
    Some(samples[samples.len() / 2] / 1e3)
}

/// The measurement, run only as a child of the test below (it prints `WAKE_US <median>`).
#[test]
fn event_poll_child() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    if let Some(us) = wake_latency_us() {
        println!("WAKE_US {us}");
    }
}

fn child(poll: Option<&str>) -> Option<f64> {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", "event_poll_tests::event_poll_child", "--nocapture", "--test-threads", "1"])
        .env(CHILD, "1");
    match poll {
        Some(value) => command.env("MAGNITUDE_EVENT_POLL_US", value),
        None => command.env_remove("MAGNITUDE_EVENT_POLL_US"),
    };
    let output = command.output().unwrap();
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .find_map(|line| line.split("WAKE_US ").nth(1).and_then(|us| us.split_whitespace().next()?.parse().ok()))
}

#[test]
fn polling_host_waits_wake_sooner_than_blocking_ones() {
    if crate::test_device().is_none() {
        return;
    }
    let Some(blocking) = child(None) else { return };
    let polling = child(Some("0")).expect("the polling child measures as the blocking one did");
    eprintln!("host wake after a 1 ms kernel: unset (cuEventSynchronize) {blocking:.1} us, MAGNITUDE_EVENT_POLL_US=0 {polling:.1} us");
    assert!(
        polling * 3.0 < blocking,
        "MAGNITUDE_EVENT_POLL_US=0 must wake well before a blocking synchronize ({polling:.1} vs {blocking:.1} us)"
    );
}
