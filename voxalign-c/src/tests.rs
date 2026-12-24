//! The C functions on a tiny model, called from Rust. CI also builds and runs the C example.

use super::*;

#[allow(dead_code)]
#[path = "../../voxalign/examples/tiny_model.rs"]
mod tiny_model;

const CPU: MaybeUninit<Device> = MaybeUninit::new(Device::Cpu);

fn last_error() -> String {
    unsafe { CStr::from_ptr(voxalign_last_error()) }
        .to_str()
        .unwrap()
        .to_owned()
}

unsafe fn text<'a>(text: *const c_char) -> &'a str {
    unsafe { string(text, "text") }.unwrap()
}

fn noise(samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| ((i * 7919) % 2003) as f32 / 2003.0 - 0.5)
        .collect()
}

/// Saves the tiny model and loads it through the C function.
fn load(name: &str) -> *mut Aligner {
    let dir = std::env::temp_dir().join(format!("voxalign-c-{name}-{}", std::process::id()));
    tiny_model::tiny_aligner().model().save(&dir).unwrap();
    let path = CString::new(dir.to_str().unwrap()).unwrap();
    let aligner = unsafe { voxalign_load(path.as_ptr(), CPU) };
    assert!(!aligner.is_null(), "{}", last_error());
    std::fs::remove_dir_all(&dir).unwrap();
    aligner
}

#[test]
fn result_has_everything() {
    let aligner = load("result");
    let samples = noise(3 * 16_000);
    let mut options = voxalign_default_options();
    options.language = c"pl".as_ptr();
    unsafe {
        let result = voxalign_align(
            aligner,
            samples.as_ptr(),
            samples.len(),
            16_000,
            c"Zażółć gęślą\njaźń, 7 razy!".as_ptr(),
            &options,
        );
        assert!(!result.is_null(), "{}", last_error());
        // The result does not need the model any more.
        voxalign_free(aligner);
        let r = &*result;
        let source = "Zażółć gęślą\njaźń, 7 razy!";
        assert_eq!(text(r.source), source);
        let elements = std::slice::from_raw_parts(r.elements, r.num_elements);
        let pieces: Vec<&str> = elements.iter().map(|e| text(e.text)).collect();
        assert_eq!(
            pieces,
            ["Zażółć", " ", "gęślą", "\n", "jaźń,", " 7 ", "razy!"]
        );
        assert_eq!(pieces.concat(), source);
        let aligned: Vec<bool> = elements.iter().map(|e| e.aligned).collect();
        assert_eq!(aligned, [true, false, true, false, true, false, true]);
        for e in elements {
            match e.aligned {
                true => assert!(0.0 <= e.start && e.start <= e.end && e.end <= 3.0),
                false => assert_eq!((e.start, e.end, e.score), (0.0, 0.0, 0.0)),
            }
        }
        assert!(r.romanized);
        assert_eq!(text(r.dropped), "");
        voxalign_result_free(result);
    }
}

#[test]
fn model_loads_from_separate_files() {
    let dir = std::env::temp_dir().join(format!("voxalign-c-files-{}", std::process::id()));
    tiny_model::tiny_aligner().model().save(&dir).unwrap();
    let (config, weights) = (dir.join("my config"), dir.join("my weights"));
    std::fs::rename(dir.join("voxalign.json"), &config).unwrap();
    std::fs::rename(dir.join("model.bpk"), &weights).unwrap();
    let path = |path: &std::path::Path| CString::new(path.to_str().unwrap()).unwrap();
    let (config, weights) = (path(&config), path(&weights));
    unsafe {
        let aligner = voxalign_load_files(config.as_ptr(), weights.as_ptr(), CPU);
        assert!(!aligner.is_null(), "{}", last_error());
        voxalign_free(aligner);
        assert!(voxalign_load_files(ptr::null(), weights.as_ptr(), CPU).is_null());
        assert_eq!(last_error(), "config is NULL");
        assert!(voxalign_load_files(config.as_ptr(), ptr::null(), CPU).is_null());
        assert_eq!(last_error(), "weights is NULL");
        assert!(voxalign_load_files(config.as_ptr(), c"missing".as_ptr(), CPU).is_null());
        assert!(last_error().contains("missing"), "{}", last_error());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn threads_share_a_model() {
    let aligner = load("threads") as usize;
    let align = move || unsafe {
        let samples = noise(16_000);
        let (data, len) = (samples.as_ptr(), samples.len());
        let aligner = aligner as *const Aligner;
        let result = voxalign_align(aligner, data, len, 16_000, c"ala ma".as_ptr(), ptr::null());
        let r = &*result;
        let words = std::slice::from_raw_parts(r.elements, r.num_elements)
            .iter()
            .filter(|e| e.aligned)
            .count();
        voxalign_result_free(result);
        words
    };
    let threads = [std::thread::spawn(align), std::thread::spawn(align)];
    assert_eq!(threads.map(|t| t.join().unwrap()), [2, 2]);
    unsafe { voxalign_free(aligner as *mut Aligner) };
}

#[test]
fn bad_arguments_are_errors() {
    unsafe {
        assert!(voxalign_load(ptr::null(), CPU).is_null());
        assert_eq!(last_error(), "model_dir is NULL");
        assert!(voxalign_load(c"\xff".as_ptr(), CPU).is_null());
        assert_eq!(last_error(), "model_dir is not UTF-8");
        assert!(voxalign_load(c"missing".as_ptr(), CPU).is_null());
        assert!(last_error().contains("voxalign.json"), "{}", last_error());
        let mut device = CPU;
        device.as_mut_ptr().cast::<i32>().write(77);
        assert!(voxalign_load(c"missing".as_ptr(), device).is_null());
        assert_eq!(last_error(), "unknown device 77");

        let text = c"ala".as_ptr();
        let align = |aligner, samples, len, text, options| {
            let result = voxalign_align(aligner, samples, len, 16_000, text, options);
            assert!(result.is_null());
            last_error()
        };
        let none = ptr::null();
        assert_eq!(
            align(ptr::null(), none, 0, text, ptr::null()),
            "aligner is NULL"
        );
        let aligner = load("arguments");
        assert_eq!(
            align(aligner, none, 5, text, ptr::null()),
            "samples is NULL"
        );
        assert_eq!(
            align(aligner, none, 0, ptr::null(), ptr::null()),
            "text is NULL"
        );
        let short = align(aligner, none, 0, text, ptr::null());
        assert!(short.contains("too short"), "{short}");
        #[cfg(not(feature = "uroman"))]
        {
            let mut options = voxalign_default_options();
            options.uroman = true;
            let error = align(aligner, none, 0, text, &options);
            assert_eq!(error, "this library was built without uroman");
        }
        voxalign_free(aligner);
        voxalign_free(ptr::null_mut());
        voxalign_result_free(ptr::null_mut());
    }
}

#[test]
fn panic_is_an_error() {
    let result: *mut AlignResult = or_null(|| panic!("broken {}", 1));
    assert!(result.is_null());
    assert_eq!(last_error(), "broken 1");
}
