//! Separate process for the persistent, single-renderer channel contract.
use bevy_zeroverse::{
    io::channels,
    sample::Sample,
    scene::{
        ZeroverseSceneType,
        procedural_indoor::layout::{IndoorLayout, IndoorManifest},
    },
};
use bevy_zeroverse_burn::dataset::{LiveDataset, LiveDatasetConfig};
use bevy_zeroverse_capture::request::CaptureRequest;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

// All of these clients share the process-wide transaction and channel pair.
static TEST: Mutex<()> = Mutex::new(());

fn client(timeout: Duration) -> LiveDataset {
    let mut config = LiveDatasetConfig {
        timeout,
        ..Default::default()
    };
    config.zeroverse_config.scene_type = ZeroverseSceneType::ProceduralIndoor;
    let dataset = LiveDataset::new(config);
    dataset.mark_initialized_for_tests();
    dataset
}

fn reply(seed: u64) {
    let scene =
        IndoorManifest::generate_with_humans(seed, IndoorLayout::Conference, 0.3, 2, 0.).unwrap();
    channels::sample_sender()
        .send(Sample {
            indoor: Some(scene),
            ..Default::default()
        })
        .unwrap();
}

#[test]
fn a_timed_out_sample_or_failure_does_not_belong_to_the_next_request() {
    let _test = TEST.lock().unwrap();
    channels::init_channels();
    let short = client(Duration::from_millis(1));
    let next = client(Duration::from_secs(5));
    for (i, stale_error) in [false, true].into_iter().enumerate() {
        let seed = 70 + 2 * i as u64;
        assert!(
            short
                .capture_request(&CaptureRequest::new(i * 2, seed))
                .is_err()
        );
        let pending = channels::app_frame_receiver()
            .unwrap()
            .lock()
            .unwrap()
            .try_recv()
            .unwrap();
        assert_eq!(pending.indoor_seed, Some(seed));
        let retry = short.capture_request(&CaptureRequest::new(i * 2 + 1, seed + 1));
        assert!(matches!(
            retry
                .err()
                .unwrap()
                .downcast_ref::<channels::RequestError>(),
            Some(channels::RequestError::Timeout { previous: true })
        ));
        assert!(matches!(
            channels::app_frame_receiver()
                .unwrap()
                .lock()
                .unwrap()
                .try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        if stale_error {
            channels::report_capture_failure("late failure".into());
        } else {
            reply(seed);
        }
        let server = thread::spawn(move || {
            let rx = channels::app_frame_receiver().unwrap().lock().unwrap();
            let current = rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(current.indoor_seed, Some(seed + 1));
            reply(seed + 1);
        });
        let current = next.capture_request(&CaptureRequest::new(i * 2 + 1, seed + 1));
        server.join().unwrap();
        assert_eq!(current.unwrap().indoor.unwrap().seed, seed + 1);
    }

    // The channel transaction also verifies the identity of its own reply.
    let server = thread::spawn(|| {
        let rx = channels::app_frame_receiver().unwrap().lock().unwrap();
        let current = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(current.indoor_seed, Some(74));
        reply(75);
    });
    let wrong = next.capture_request(&CaptureRequest::new(4, 74));
    server.join().unwrap();
    assert!(
        wrong
            .err()
            .unwrap()
            .to_string()
            .contains("identity mismatch")
    );
}

#[test]
fn a_main_thread_startup_timeout_never_marks_the_handle_ready() {
    let _test = TEST.lock().unwrap();
    let ready = Arc::new(AtomicBool::new(false));
    let mut config = LiveDatasetConfig {
        app_on_main_thread: true,
        app_ready: Some(ready.clone()),
        timeout: Duration::from_millis(10),
        ..Default::default()
    };
    config.zeroverse_config.scene_type = ZeroverseSceneType::ProceduralIndoor;
    let dataset = LiveDataset::new(config);
    assert!(
        dataset
            .initialize()
            .unwrap_err()
            .to_string()
            .contains("initialization timed out")
    );
    for _ in 0..2 {
        let error = dataset
            .capture_request(&CaptureRequest::new(0, 70))
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("initialization timed out"),
            "{error}"
        );
    }
    assert!(!ready.load(Ordering::Acquire));
}

#[test]
fn queued_clients_expire_without_signaling_or_stealing_a_reply() {
    let _test = TEST.lock().unwrap();
    channels::init_channels();
    let owner = thread::spawn(|| {
        client(Duration::from_secs(10))
            .capture_request(&CaptureRequest::new(0, 76))
            .unwrap()
            .indoor
            .unwrap()
            .seed
    });
    let requests = channels::app_frame_receiver().unwrap().lock().unwrap();
    let active = requests.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(active.indoor_seed, Some(76));

    // Hold the first reply until both kinds of waiter have exhausted their
    // own deadlines. A lock without a deadline would wait for this reply.
    let (sender, results) = mpsc::channel();
    let timeout = Duration::from_millis(15);
    let waiters = [true, false].map(|burn| {
        let sender = sender.clone();
        thread::spawn(move || {
            let expired = if burn {
                let result = client(timeout).capture_request(&CaptureRequest::new(1, 77));
                matches!(
                    result
                        .err()
                        .as_ref()
                        .and_then(|e| e.downcast_ref::<channels::RequestError>()),
                    Some(channels::RequestError::Timeout { previous: true })
                )
            } else {
                let request = channels::AppFrameRequest {
                    indoor_seed: Some(78),
                    ..Default::default()
                };
                matches!(
                    channels::request_sample(request, timeout),
                    Err(channels::RequestError::Timeout { previous: true })
                )
            };
            sender.send(expired).unwrap();
        })
    });
    let timed_out = (0..2).all(|_| results.recv_timeout(Duration::from_secs(2)) == Ok(true));
    reply(76);
    assert_eq!(owner.join().unwrap(), 76);
    for waiter in waiters {
        waiter.join().unwrap();
    }
    assert!(timed_out, "a queued client waited for the owner to finish");
    assert!(matches!(
        requests.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
}
