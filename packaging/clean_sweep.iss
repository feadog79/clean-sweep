; Inno Setup script for Clean Sweep (Windows x64, PyInstaller --onedir layout).
; Uses --onedir intentionally so Qt/PySide6 DLLs remain separate, replaceable files (LGPL-3.0).
; Preserves per-user settings and logs under %LOCALAPPDATA%\Clean Sweep on uninstall.

#ifndef AppVersion
  #define AppVersion "0.2.0"
#endif

[Setup]
AppId={{8D6E6B7A-4A5F-4E9C-9D31-2B7F8E1A04C5}
AppName=Clean Sweep
AppVersion={#AppVersion}
AppPublisher=Joe Wilson
AppPublisherURL=https://github.com/feadog79/clean-sweep
AppSupportURL=https://github.com/feadog79/clean-sweep/issues
DefaultDirName={autopf}\Clean Sweep
DefaultGroupName=Clean Sweep
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir=..\dist
OutputBaseFilename=Clean-Sweep-{#AppVersion}-windows-x64-setup
SetupIconFile=..\assets\brand\clean-sweep.ico
UninstallDisplayIcon={app}\Clean Sweep.exe
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\Clean Sweep\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Clean Sweep"; Filename: "{app}\Clean Sweep.exe"
Name: "{group}\{cm:UninstallProgram,Clean Sweep}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Clean Sweep"; Filename: "{app}\Clean Sweep.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Clean Sweep.exe"; Description: "{cm:LaunchProgram,Clean Sweep}"; Flags: nowait postinstall skipifsilent
