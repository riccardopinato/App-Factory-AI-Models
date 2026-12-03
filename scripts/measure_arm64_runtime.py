#!/usr/bin/env python3
"""Actual ARM64 Flutter release APK size delta: baseline vs bundled TFLite CPU.

Only BUILD + size. Android device inference is NOT executed by this script.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

CPU_RUNTIME="org.tensorflow:tensorflow-lite:2.17.0"
MODEL_SHA="09e5e2a9dfb2d8ed78802bf18ce297bff54281a66ca18e0c23d69ca14f822a83"
MODEL_BYTES=18800

KOTLIN="""package com.example.tinyai_smoke
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "tinyai_cpu_probe")
            .setMethodCallHandler { call, result ->
                if (call.method != "infer") {
                    result.notImplemented()
                    return@setMethodCallHandler
                }
                try {
                    val bytes = assets.open("micro_speech_quantized.tflite")
                        .use { it.readBytes() }
                    val model = ByteBuffer.allocateDirect(bytes.size)
                        .order(ByteOrder.nativeOrder())
                    model.put(bytes)
                    model.rewind()
                    Interpreter(model, Interpreter.Options().setNumThreads(1)).use { itp ->
                        val input = ByteBuffer.allocateDirect(itp.getInputTensor(0).numBytes())
                            .order(ByteOrder.nativeOrder())
                        val output = ByteBuffer.allocateDirect(itp.getOutputTensor(0).numBytes())
                            .order(ByteOrder.nativeOrder())
                        itp.run(input, output)
                        result.success(mapOf("inputBytes" to input.capacity(),
                            "outputBytes" to output.capacity(), "modelBytes" to bytes.size))
                    }
                } catch (e: Exception) {
                    result.error("TINYAI_RUNTIME_FAILURE", e.toString(), null)
                }
            }
    }
}
"""

def execute(cmd,cwd):
    print("RUN"," ".join(cmd),flush=True)
    subprocess.run(cmd,cwd=cwd,check=True)

def details(path):
    if not path.exists():
        raise FileNotFoundError(f"release APK not produced: {path}")
    libs=[]
    with zipfile.ZipFile(path) as archive:
        for i in archive.infolist():
            if i.filename.startswith("lib/") and i.filename.endswith(".so"):
                libs.append({"name":i.filename,"bytes":i.file_size,
                             "compressed":i.compress_size})
    return {"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "native_libraries":libs}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path",required=True)
    parser.add_argument("--build-dir",default="build/arm64-cpu-benchmark")
    args=parser.parse_args()
    model=Path(args.model_path).resolve()
    data=model.read_bytes()
    if len(data)!=MODEL_BYTES or hashlib.sha256(data).hexdigest()!=MODEL_SHA:
        raise ValueError("model source does not match certified TAI-013 checksum")
    root=Path(args.build_dir).resolve()
    root.mkdir(parents=True,exist_ok=True)
    app=root/"tinyai_smoke"
    if app.exists():shutil.rmtree(app)
    execute(["flutter","create","--platforms=android","--project-name","tinyai_smoke",str(app)],root)
    gradle=app/"android/app/build.gradle.kts"
    config=gradle.read_text(encoding="utf-8")
    if "minSdk = flutter.minSdkVersion" not in config:
        raise ValueError("unrecognized Flutter Android minSdk syntax")
    gradle.write_text(config.replace("minSdk = flutter.minSdkVersion","minSdk = 26"),encoding="utf-8")
    command=["flutter","build","apk","--release","--target-platform","android-arm64","--split-per-abi"]
    execute(command,app)
    apk=app/"build/app/outputs/flutter-apk/app-arm64-v8a-release.apk"
    baseline=details(apk)
    shutil.copy2(apk,root/"baseline-arm64-release.apk")
    gradle.write_text(gradle.read_text(encoding="utf-8")+
                      '\ndependencies {\n    implementation("'+CPU_RUNTIME+'")\n}\n',encoding="utf-8")
    activity=app/"android/app/src/main/kotlin/com/example/tinyai_smoke/MainActivity.kt"
    if not activity.exists():raise FileNotFoundError("MainActivity.kt template changed")
    activity.write_text(KOTLIN,encoding="utf-8")
    asset=app/"android/app/src/main/assets/micro_speech_quantized.tflite"
    asset.parent.mkdir(parents=True,exist_ok=True)
    asset.write_bytes(data)
    execute(command,app)
    variant=details(apk)
    delta=variant["bytes"]-baseline["bytes"]
    if delta<=MODEL_BYTES:
        raise ValueError("runtime not present or release shrinker eliminated dependency")
    report={"result":"ARM64_RELEASE_APKS_BUILT_NOT_HARDWARE_INFERENCE",
            "model_id":"TAI-013","model_bytes":MODEL_BYTES,"model_sha256":MODEL_SHA,
            "runtime":CPU_RUNTIME,"baseline":baseline,"cpu_runtime_plus_model":variant,
            "delta_bytes":delta,"delta_excluding_model_bytes":delta-MODEL_BYTES,
            "real_android_inference_executed":False,"gpu_dependency":False,
            "app_type":"isolated Flutter Android ARM64 release benchmark, not a consumer"}
    (root/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("TINYAI_CPU_ARM64_REPORT",json.dumps(report,sort_keys=True),flush=True)

if __name__=="__main__":
    main()
