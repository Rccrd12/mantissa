; packaging/windows/mantissa-ik2.iss - the Windows installer (Inno Setup 6) of the prebuilt zip's folder.
; The release workflow compiles it after package.py:
;   ISCC /DAppVersion=v1.1.70-win1 /DSourceDir=dist\mantissa-ik2-windows-x64-v1.1.70-win1 /DOutputDir=dist mantissa-ik2.iss
; Per-user (no admin): into %LOCALAPPDATA%\Programs\Inkling 2 Mini, a Start menu entry that runs START-MANTISSA-IK2.bat.
; The model is not in it: the first start asks before downloading it into the folder's models\.

#ifndef AppVersion
  #define AppVersion "dev"
#endif
#ifndef SourceDir
  #error SourceDir (the folder package.py made) is needed
#endif
#ifndef OutputDir
  #define OutputDir "."
#endif

[Setup]
AppId={{6C1B3A52-7D4E-4E0B-9A41-1F3C2B7D9E11}
AppName=Inkling 2 Mini (mantissa-ik2)
AppVersion={#AppVersion}
AppPublisher=mantissa-ik2
AppPublisherURL=https://github.com/Rccrd12/mantissa
DefaultDirName={localappdata}\Programs\Inkling 2 Mini
DefaultGroupName=Inkling 2 Mini
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
OutputDir={#OutputDir}
OutputBaseFilename=mantissa-ik2-windows-x64-{#AppVersion}-setup
Compression=lzma2/fast
SolidCompression=yes
LicenseFile={#SourceDir}\LICENSE
InfoBeforeFile={#SourceDir}\README-WINDOWS.txt
UninstallDisplayName=Inkling 2 Mini (mantissa-ik2)
WizardStyle=modern

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\Inkling 2 Mini"; Filename: "{app}\START-MANTISSA-IK2.bat"; WorkingDir: "{app}"; Comment: "Start the server on http://127.0.0.1:18000/v1"
Name: "{group}\Inkling 2 Mini - check the PC"; Filename: "{cmd}"; Parameters: "/k ""{app}\START-MANTISSA-IK2.bat"" --check"; WorkingDir: "{app}"
Name: "{group}\Inkling 2 Mini - speed test"; Filename: "{cmd}"; Parameters: "/k ""{app}\START-MANTISSA-IK2.bat"" --bench"; WorkingDir: "{app}"; Comment: "A 5,500-token prompt at 131K context and 512 tokens, with a summary to paste into an issue"
Name: "{group}\Inkling 2 Mini folder"; Filename: "{app}"
Name: "{group}\Uninstall Inkling 2 Mini"; Filename: "{uninstallexe}"
Name: "{userdesktop}\Inkling 2 Mini"; Filename: "{app}\START-MANTISSA-IK2.bat"; WorkingDir: "{app}"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "A desktop shortcut"; GroupDescription: "Shortcuts:"

[Run]
Filename: "{app}\START-MANTISSA-IK2.bat"; WorkingDir: "{app}"; Description: "Start Inkling 2 Mini now (asks before downloading the 17.6 GB model)"; Flags: postinstall nowait skipifsilent shellexec

[UninstallDelete]
; what the first start writes: the tokenizer, the config, Python's caches (the downloaded model in models\ too)
Type: filesandordirs; Name: "{app}\ik2"
Type: files; Name: "{app}\mantissa-ik2.json"
Type: files; Name: "{app}\prompt-5500.txt"
Type: files; Name: "{app}\bench-result.txt"
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\serve\__pycache__"
Type: filesandordirs; Name: "{app}\tools\__pycache__"
