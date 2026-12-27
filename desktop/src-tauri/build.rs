fn main() {
    // Tauri puts his icon in the program here, and doesn't ask for this to be
    // run again once it is drawn anew: the old one would stay.
    println!("cargo:rerun-if-changed=icons");
    tauri_build::build()
}
