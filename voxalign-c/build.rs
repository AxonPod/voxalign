//! Writes `include/voxalign.h` from the Rust code.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=cbindgen.toml");
    println!("cargo::rerun-if-changed=src/lib.rs");
    println!("cargo::rerun-if-changed=include/voxalign.h");
    let header = cbindgen::generate(".").expect("the C header can be generated");
    header.write_to_file("include/voxalign.h");

    // Programs find the library next to them or on the library path, not where it was built.
    let name = match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => "-Wl,-install_name,@rpath/libvoxalign.dylib",
        Ok("linux") => "-Wl,-soname,libvoxalign.so",
        _ => return,
    };
    println!("cargo::rustc-cdylib-link-arg={name}");
}
