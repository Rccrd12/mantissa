; packaging/windows/mantissa.iss - Mantissa-Setup.exe (Inno Setup 6): Mantissa for Windows, the folder package_app.py
; made.  The release workflow compiles it after package_app.py:
;   ISCC /DAppVersion=1.2.0 /DSourceDir=dist\Mantissa /DOutputDir=dist mantissa.iss
; Per-user (no admin): into %LOCALAPPDATA%\Programs\Mantissa, "Mantissa" in the Start menu: Mantissa.exe, the app's
; window (packaging/windows/app; the shortcut has its AppUserModelID, so the window's taskbar button pins it).  The
; models are not in it:
; the first start finds them on the PC or downloads them (after asking) into Mantissa-data\models beside that folder,
; which an update keeps and an uninstall deletes only when asked.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #error SourceDir (the folder package_app.py made) is needed
#endif
#ifndef OutputDir
  #define OutputDir "."
#endif

[Setup]
AppId={{CAEEE227-95B2-4F46-AF6C-7F436D86E9A8}
AppName=Mantissa
AppVersion={#AppVersion}
AppVerName=Mantissa {#AppVersion}
VersionInfoVersion={#AppVersion}
AppPublisher=Mantissa
AppPublisherURL=https://github.com/Rccrd12/mantissa
AppSupportURL=https://github.com/Rccrd12/mantissa/issues
AppUpdatesURL=https://github.com/Rccrd12/mantissa/releases/latest
DefaultDirName={localappdata}\Programs\Mantissa
DefaultGroupName=Mantissa
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
DisableReadyPage=yes
; (the folder page stays: the models, ~35 GB, go beside the folder chosen there)
DisableDirPage=no
; the model and its index, beside the folder (Mantissa-data\models): asked for up front, so a full disk shows here
ExtraDiskSpaceRequired=38000000000
OutputDir={#OutputDir}
OutputBaseFilename=Mantissa-Setup
SetupIconFile={#SourceDir}\mantissa.ico
UninstallDisplayIcon={app}\mantissa.ico
UninstallDisplayName=Mantissa
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=4
WizardStyle=modern
CloseApplications=yes

[Messages]
WelcomeLabel2=This installs Mantissa [ver]: big mixture-of-experts models on your own NVIDIA GPU, with a chat in a window of its own and an OpenAI-compatible server.%n%nYou need an NVIDIA RTX 20, 30, 40 or 50 series GPU with 6 GB of VRAM or more (8 GB recommended), the NVIDIA driver 580 or newer, 16 GB of RAM or more (32 GB recommended) and about 40 GB free on an SSD.%n%nNothing else to install: no CUDA, Visual Studio or Python. The first start finds the model if it is already on the PC, or downloads it (after asking).
SelectDirBrowseLabel=Mantissa goes into this folder, and the models (about 35 GB) into Mantissa-data beside it. A fast SSD is best. To continue, click Next.

[Tasks]
Name: "desktopicon"; Description: "A desktop shortcut"; GroupDescription: "Shortcuts:"; Flags: unchecked

[InstallDelete]
; an update: what the release before installed, so no file of it is left behind (the configs, beside, stay)
Type: filesandordirs; Name: "{app}\serve"
Type: filesandordirs; Name: "{app}\tools"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\docs"
Type: filesandordirs; Name: "{app}\third_party"
Type: filesandordirs; Name: "{app}\build"
Type: filesandordirs; Name: "{app}\build-vision"
; the Start menu folder of the releases before 2.0.0 (Mantissa, set up again, check this PC, speed test, folder, uninstall)
Type: filesandordirs; Name: "{autoprograms}\Mantissa"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
; one entry in the Start menu, Mantissa: setting up again and its folder are in its window (Settings > About), the
; uninstall in Windows' Settings > Apps
Name: "{autoprograms}\Mantissa"; Filename: "{app}\Mantissa.exe"; WorkingDir: "{app}"; Comment: "Start Mantissa: its window, then the model you choose"; AppUserModelID: "Rccrd12.Mantissa"
Name: "{userdesktop}\Mantissa"; Filename: "{app}\Mantissa.exe"; WorkingDir: "{app}"; AppUserModelID: "Rccrd12.Mantissa"; Tasks: desktopicon

[Run]
Filename: "{app}\Mantissa.exe"; WorkingDir: "{app}"; Description: "Start Mantissa now (the first start sets it up and asks before downloading the model)"; Flags: postinstall nowait skipifsilent

[Registry]
; Settings > Connect your tools' Start with Windows (serve/server.py writes it): gone with Mantissa
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: none; ValueName: "Mantissa"; Flags: uninsdeletevalue dontcreatekey
; Windows Toast notifications: Mantissa's name and icon in the notification header (Rccrd12.Mantissa), gone on uninstall
Root: HKCU; Subkey: "Software\Classes\AppUserModelId\Rccrd12.Mantissa"; ValueType: string; ValueName: "DisplayName"; ValueData: "Mantissa"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\AppUserModelId\Rccrd12.Mantissa"; ValueType: string; ValueName: "IconUri"; ValueData: "{app}\serve\web\icon-192.png"; Flags: uninsdeletekey

[UninstallDelete]
; what Mantissa wrote beside itself: the configs, their start scripts and logs, the reports, Python's caches
Type: files; Name: "{app}\mantissa-*.json"
Type: files; Name: "{app}\mantissa-*.log"
Type: files; Name: "{app}\mantissa-*.txt"
Type: files; Name: "{app}\run-mantissa-*.bat"
Type: files; Name: "{app}\mantissa-app.lock"
Type: files; Name: "{app}\.mantissa-*.json"
Type: files; Name: "{app}\.mantissa-*.tmp"
Type: files; Name: "{app}\*.experts-learned.bin"
; Settings > Use on other devices's Same chats everywhere: the chats shared with the phone
Type: filesandordirs; Name: "{app}\chats-sync"
; Mantissa.exe's window: the page's storage (its settings, the chats) and WebView2's cache
Type: filesandordirs; Name: "{localappdata}\com.rccrd12.mantissa"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: filesandordirs; Name: "{app}\serve"
Type: filesandordirs; Name: "{app}\tools"
Type: filesandordirs; Name: "{app}\build"
Type: dirifempty; Name: "{app}"

[Code]
function NvidiaSmiAnswers(): Boolean;
var
  Code: Integer;
begin
  Result := Exec(ExpandConstant('{cmd}'), '/c nvidia-smi -L >nul 2>nul', '', SW_HIDE, ewWaitUntilTerminated, Code)
            and (Code = 0);
end;

function InitializeSetup(): Boolean;
begin
  Result := True;
  if (not WizardSilent()) and (not NvidiaSmiAnswers()) then
    Result := MsgBox('No NVIDIA GPU was found (nvidia-smi did not answer).' + #13#10#13#10 +
                     'Mantissa needs an NVIDIA GPU and its driver (580 or newer, from nvidia.com/drivers). ' +
                     'Install it anyway?', mbConfirmation, MB_YESNO) = IDYES;
end;

function ModelsDir(): String;
begin
  Result := ExtractFileDir(ExpandConstant('{app}')) + '\Mantissa-data';
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  App: String;
begin
  // what Mantissa wrote in its folder besides the names [UninstallDelete] lists (the experts it learned, a bench's or
  // another version's files): the folder goes whole, so a new install starts from the setup.  Only a folder named
  // Mantissa (the default {localappdata}\Programs\Mantissa), never a folder of the user's own chosen as the target.
  App := ExpandConstant('{app}');
  if (CurUninstallStep = usPostUninstall) and DirExists(App) and (CompareText(ExtractFileName(App), 'Mantissa') = 0) then
    DelTree(App, True, True, True);
  if (CurUninstallStep = usPostUninstall) and DirExists(ModelsDir()) and (not UninstallSilent()) then
    if MsgBox('Also delete the models Mantissa downloaded?' + #13#10#13#10 + ModelsDir() + #13#10#13#10 +
              'They take tens of GB. Keep them if you will install Mantissa again: it finds them there.',
              mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      DelTree(ModelsDir(), True, True, True);
end;
