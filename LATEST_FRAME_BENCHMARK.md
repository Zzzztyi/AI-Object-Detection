# Latest-frame camera mode

## Scope

The normal webcam and video pipeline reads and processes frames synchronously.
When a camera delivers frames faster than inference can use them, a queued frame
may already be stale. The optional `--latest-frame` mode opens the camera in a
single producer thread and keeps only the newest delivered frame in a bounded
slot. Inference and the broad detection/target-search logic remain unchanged.

Use `python webcam_live.py --latest-frame` for a camera. It intentionally skips
frames when processing falls behind. For all-frame recorded-video export, use
the standard mode; constant-rate MP4 export is disallowed with latest-frame mode
to avoid misleading video timing. Frame numbers in CSV count analyzed frames.
The overlay separately shows inference throughput, skipped **delivered** frames
and elapsed time from capture read completion to inference result. None of
these is a measurement of physical camera-to-screen latency.

## Controlled simulation

Run:

    python benchmark_latest_frame.py

A synthetic 30 FPS producer feeds an eight-frame FIFO; each consumer iteration
uses a fixed 100 ms sleep to represent work, not actual neural-network inference.
Both paths consume 20 frames, repeated three times with alternating order.
The frame source timestamp is recorded at production, and result age is measured
after the simulated processing delay. Median of the three trial medians:

| Metric | Synchronous FIFO | Latest-only |
| --- | ---: | ---: |
| Frames processed per trial | 20 | 20 |
| Age at dispatch (ms) | 234.81 | 1.90 |
| Age at result (ms) | 334.91 | 102.09 |
| Source sequence gaps | 31 | 38 |

The latest-only path reduces stale-frame age in this **specific buffered-source
simulation** by about 70%, not the model's actual inference time. The FIFO is
also bounded and can discard frames. A real camera may have a different buffer
size, frame rate, and capture backend; no physical Mac was tested.

## Engineering checks

- 28 unit tests passed, including newest-only frame selection, no duplicate
  sequence delivery, producer thread ownership, copying reused buffers, camera
  open/read failure, bounded shutdown, CLI constraints and CSV frame numbering.
- Actual OpenCV capture on the existing six-frame MP4 fixture returned
  monotonically increasing sequences through frame six and released normally.
- Real Everyday model replay of the six-frame fixture, using the existing phone
  target overlay and standard recorded-video mode, reproduced all 18 prior
  CSV detections byte-for-byte, with no detections in the last two blank frames.
  The output contained all six frames. The recorded-video path remains
  synchronous and does not use the latest-only reader.
- Actual Everyday model with the same OpenCV file presented as a paced 10 Hz
  laboratory source used the latest-frame entry point: two analyzed frames,
  four skipped delivered frames, six detections on the first processed
  view and zero on the final blank view; capture release confirmed. This is a
  file-backed simulation, not a physical camera test.
- Actual Streamlit image and phone target search ran both models; broad
  detection count remained eight before and after search.
