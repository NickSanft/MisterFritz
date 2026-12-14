; Mister Fritz's installer hooks (bundle.windows.nsis.installerHooks in
; tauri.conf.json), included by Tauri's NSIS template.
;
; Uninstalling deletes the Startup-folder shortcut that Settings > Fritz >
; Start with Windows makes (src/autostart.rs, SHORTCUT), when it starts
; this install's exe (one naming another copy is that copy's). After the
; uninstall, so one cancelled at "Fritz is running" keeps it. A per-user
; uninstaller runs as the owner, so $SMSTARTUP is their Startup folder.
; Installing a new version uninstalls the old one first by default, which
; runs this too: Fritz makes the shortcut again at the new version's first
; start, when the owner had chosen it.
!macro NSIS_HOOK_POSTUNINSTALL
  !insertmacro IsShortcutTarget "$SMSTARTUP\Mister Fritz.lnk" "$INSTDIR\${MAINBINARYNAME}.exe"
  Pop $0
  ${If} $0 = 1
    Delete "$SMSTARTUP\Mister Fritz.lnk"
  ${EndIf}
!macroend
