; Mister Fritz's installer hooks (bundle.windows.nsis.installerHooks in
; tauri.conf.json), included by Tauri's NSIS template.

; -- His brain (plan 19, I6) --
;
; The installer carries the brain pack in the folder FRITZ_BRAIN_PACK names
; as it is built (scripts/build_brain_pack.py made it), and puts it in
; $INSTDIR\brain, where the desk looks for it (src/brain_host.rs). Built
; without the variable, it carries the desk alone. NSIS leaves one that isn't
; set as it is written, which is how that is told.
!searchparse /noerrors "$%FRITZ_BRAIN_PACK%" "%FRITZ_BRAIN" FRITZ_DESK_ALONE
!ifdef FRITZ_DESK_ALONE
  !warning "FRITZ_BRAIN_PACK isn't set: this installer carries the desk alone."
!else if ! /FileExists "$%FRITZ_BRAIN_PACK%\python\python.exe"
  !error "FRITZ_BRAIN_PACK names no brain pack: $%FRITZ_BRAIN_PACK%"
!endif

!define FRITZ_SHELL "${__FILEDIR__}\.."

; Take an installed brain out, all of it or none. Nothing of an old
; version's may stay beside a new one's, as Python would load it, and half a
; brain is none.
;
; Fritz is closed first, as the template does it: his end ends his brain
; (the job in src/brain_host.rs), and Windows lets go of its files a moment
; later. Nothing is deleted before two things can be done. python.exe opens
; for writing, which Windows refuses while it runs; and his folder takes
; another name, which Windows refuses while any file in it is open, or a
; program's current folder is in it.
!macro FRITZ_TAKE_BRAIN_OUT
  !insertmacro CheckIfAppIsRunning "${MAINBINARYNAME}.exe" "${PRODUCTNAME}"
  ${If} ${FileExists} "$INSTDIR\brain\*.*"
    DetailPrint "Taking out the brain that is there..."
    SetDetailsPrint none
    StrCpy $R9 0
    ${Do}
      ; What a scanner kept of one before, below.
      !insertmacro FRITZ_DELETE_PARTS "$INSTDIR\brain-old"
      ClearErrors
      ${If} ${FileExists} "$INSTDIR\brain\python\python.exe"
        FileOpen $R8 "$INSTDIR\brain\python\python.exe" a
        FileClose $R8
      ${EndIf}
      ${IfNot} ${Errors}
        Rename "$INSTDIR\brain" "$INSTDIR\brain-old"
        ${IfNot} ${Errors}
          ${ExitDo}
        ${EndIf}
      ${EndIf}
      IntOp $R9 $R9 + 1
      ${If} $R9 = 40
        StrCpy $R9 0
        ${If} ${Cmd} `MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "His brain's files are in use, so nothing has been changed. Close what is using them, then try again." /SD IDCANCEL IDCANCEL`
          SetDetailsPrint lastused
          Abort "His brain's files are in use."
        ${EndIf}
      ${EndIf}
      Sleep 250
    ${Loop}
    ; A scanner may still open one as it goes.
    StrCpy $R9 0
    ${Do}
      !insertmacro FRITZ_DELETE_PARTS "$INSTDIR\brain-old"
      IntOp $R9 $R9 + 1
      ${IfNot} ${FileExists} "$INSTDIR\brain-old\python\*.*"
      ${AndIfNot} ${FileExists} "$INSTDIR\brain-old\app\*.*"
        ; What is left is none of his, so it goes back where it was.
        ${If} ${FileExists} "$INSTDIR\brain-old\*.*"
          Rename "$INSTDIR\brain-old" "$INSTDIR\brain"
        ${EndIf}
        ${ExitDo}
      ${EndIf}
      ${If} $R9 = 40
        ${ExitDo}
      ${EndIf}
      Sleep 250
    ${Loop}
    ClearErrors
    SetDetailsPrint lastused
  ${EndIf}
!macroend

; The pack's own parts, and their folder if it is empty then: never the
; folder whole, as the person chose where this is installed.
!macro FRITZ_DELETE_PARTS AT
  RMDir /r "${AT}\python"
  RMDir /r "${AT}\app"
  RMDir /r "${AT}\nltk_data"
  Delete "${AT}\LICENSES.txt"
  RMDir "${AT}"
!macroend

; Before the desk's own files. Each of his 32,000 isn't named as it goes in:
; the list would take longer than the files.
!macro NSIS_HOOK_PREINSTALL
  !insertmacro FRITZ_TAKE_BRAIN_OUT
  !ifndef FRITZ_DESK_ALONE
    DetailPrint "Putting his brain in. It is 32,000 small files, so this takes a while..."
    SetDetailsPrint none
    SetOutPath "$INSTDIR\brain"
    File /r "$%FRITZ_BRAIN_PACK%\*.*"
    SetOutPath "$INSTDIR"
    SetDetailsPrint lastused
  !endif
!macroend

; The terms, and the licences of what is other people's (gathered by
; scripts/licences.mjs as the installer is built; his brain's are in
; brain\LICENSES.txt). Then the size Installed apps shows, which the
; template takes before any of this is counted.
!macro NSIS_HOOK_POSTINSTALL
  File "${FRITZ_SHELL}\..\..\LICENSE.txt"
  File "${FRITZ_SHELL}\target\LICENSES.txt"
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  WriteRegDWORD SHCTX "${UNINSTKEY}" "EstimatedSize" "$0"
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  !insertmacro FRITZ_TAKE_BRAIN_OUT
  Delete "$INSTDIR\LICENSE.txt"
  Delete "$INSTDIR\LICENSES.txt"
!macroend

; -- What Ollama may hold (plan 26, E1) --
;
; The two variables the setup's tick gives Ollama (src/ollama_memory.rs). An
; uninstall takes away those Fritz wrote, by his own note of what he wrote,
; and leaves one that has been changed since, or was somebody else's.
!define FRITZ_OLLAMA_WROTE "Software\com.divora.fritz\OllamaMemory"

!macro FRITZ_TAKE_AWAY NAME
  ReadRegStr $0 HKCU "${FRITZ_OLLAMA_WROTE}" "${NAME}"
  ReadRegStr $1 HKCU "Environment" "${NAME}"
  ${If} $0 != ""
  ${AndIf} $0 == $1
    DeleteRegValue HKCU "Environment" "${NAME}"
    StrCpy $2 1
  ${EndIf}
!macroend

!macro FRITZ_LET_OLLAMA_BE
  StrCpy $2 0
  !insertmacro FRITZ_TAKE_AWAY "LLAMA_ARG_CTX_CHECKPOINTS"
  !insertmacro FRITZ_TAKE_AWAY "LLAMA_ARG_CACHE_RAM"
  DeleteRegKey HKCU "${FRITZ_OLLAMA_WROTE}"
  DeleteRegKey /ifempty HKCU "Software\com.divora.fritz"
  ${If} $2 = 1
    ; As setx tells Windows: what is started from now on is without them.
    SendMessage ${HWND_BROADCAST} ${WM_SETTINGCHANGE} 0 "STR:Environment" /TIMEOUT=1000
  ${EndIf}
  ClearErrors
!macroend

; -- Starting with Windows (plan 17, PR 18) --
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
  ; Not as a new version is put in over this one. The installer runs the
  ; uninstaller where it lies then, under its own name; uninstalling, it runs
  ; from a copy of itself in the temporary folder, under another.
  ${If} $EXEFILE != "uninstall.exe"
    !insertmacro FRITZ_LET_OLLAMA_BE
  ${EndIf}
!macroend
