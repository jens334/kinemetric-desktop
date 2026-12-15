use std::sync::Mutex;
use tauri::{Manager, RunEvent};
use tauri_plugin_shell::process::CommandChild;
use tauri_plugin_shell::ShellExt;
use tauri_plugin_updater::UpdaterExt;

struct SidecarState(Mutex<Option<CommandChild>>);

#[tauri::command]
async fn check_and_install_update(app: tauri::AppHandle) -> Result<String, String> {
    let updater = app.updater().map_err(|e| e.to_string())?;
    if let Some(update) = updater.check().await.map_err(|e| e.to_string())? {
        update
            .download_and_install(|_, _| {}, || {})
            .await
            .map_err(|e| e.to_string())?;
        app.restart();
    }
    Ok("UP_TO_DATE".to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(SidecarState(Mutex::new(None)))
        .setup(|app| {
            let sidecar_cmd = app.shell().sidecar("orbbec-engine")?;
            let (_rx, child) = sidecar_cmd.spawn()?;
            let state = app.state::<SidecarState>();
            *state.0.lock().unwrap() = Some(child);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![check_and_install_update])
        .build(tauri::generate_context!())
        .expect("Fout bij starten van KineMetric 3D");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            let state = app_handle.state::<SidecarState>();
            if let Some(child) = state.0.lock().unwrap().take() {
                let _ = child.kill();
            }
        }
    });
}
