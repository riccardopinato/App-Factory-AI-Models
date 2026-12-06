use fasttext_pure_rs::FastText;
use jni::objects::{JByteArray, JObject, JString};
use jni::sys::{jlong, jstring};
use jni::JNIEnv;
use std::io::Cursor;

fn java_error(env: &mut JNIEnv, value: &str) {
    let _ = env.throw_new("java/lang/IllegalArgumentException", value);
}

#[no_mangle]
pub extern "system" fn Java_com_appfactory_tinyai_fasttext_FastTextNative_open(
    mut env: JNIEnv,
    _this: JObject,
    raw: JByteArray,
) -> jlong {
    let bytes = match env.convert_byte_array(&raw) {
        Ok(value) => value,
        Err(_) => {
            java_error(&mut env, "Invalid source model bytes");
            return 0;
        }
    };
    if !matches!(bytes.len(), 938_013 | 718_004 | 705_637) {
        java_error(&mut env, "Only source-pinned TAI-001/025/026 fastText model sizes are supported");
        return 0;
    }
    let model = match FastText::load_from_reader(Cursor::new(bytes)) {
        Ok(value) => value,
        Err(_) => {
            java_error(&mut env, "Original fastText compressed model did not load");
            return 0;
        }
    };
    Box::into_raw(Box::new(model)) as jlong
}

#[no_mangle]
pub extern "system" fn Java_com_appfactory_tinyai_fasttext_FastTextNative_predict(
    mut env: JNIEnv,
    _this: JObject,
    ptr: jlong,
    value: JString,
) -> jstring {
    if ptr == 0 {
        java_error(&mut env, "Open original fastText model first");
        return std::ptr::null_mut();
    }
    let text = match env.get_string(&value) {
        Ok(t) => t.to_string_lossy().into_owned(),
        Err(_) => {
            java_error(&mut env, "Invalid UTF-8 input text");
            return std::ptr::null_mut();
        }
    };
    if text.is_empty() || text.chars().count() > 8192 {
        java_error(&mut env, "Input must contain 1..8192 Unicode characters");
        return std::ptr::null_mut();
    }
    // SAFETY: Kotlin serializes all JNI methods on one executor and invokes
    // close only after queued predictions. The model pointer is never exposed.
    let model = unsafe { &*(ptr as *const FastText) };
    let prediction = match model.predict(&text, 1, 0.0) {
        Ok(items) => match items.into_iter().next() {
            Some(item) => item,
            None => {
                java_error(&mut env, "fastText cannot classify this text");
                return std::ptr::null_mut();
            }
        },
        Err(_) => {
            java_error(&mut env, "fastText cannot classify this text");
            return std::ptr::null_mut();
        }
    };
    let response = format!("{}|{:.8}", prediction.label, prediction.probability);
    match env.new_string(response) {
        Ok(text) => text.into_raw(),
        Err(_) => {
            java_error(&mut env, "Failed to return fastText language label");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_appfactory_tinyai_fasttext_FastTextNative_close(
    _env: JNIEnv,
    _this: JObject,
    ptr: jlong,
) {
    if ptr != 0 {
        // SAFETY: Kotlin invalidates the handle immediately after one close,
        // serialized against predict/open using its dedicated worker.
        unsafe { drop(Box::from_raw(ptr as *mut FastText)); }
    }
}
