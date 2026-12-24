; Inno Setup script for Pedestal RF (Windows x64, PyInstaller --onedir layout).
; Uses --onedir intentionally so Qt/PySide6 DLLs remain separate, replaceable files (LGPL-3.0).
; Preserves per-user settings and logs under %LOCALAPPDATA%\Pedestal RF on uninstall.

#ifndef AppVersion
  #define AppVersion "0.3.0"
#endif

[Setup]
AppId={{8D6E6B7A-4A5F-4E9C-9D31-2B7F8E1A04C5}
AppName=Pedestal RF
AppVersion={#AppVersion}
AppPublisher=Joe Wilson
AppPublisherURL=https://github.com/jw7997/pedestal-rf
AppSupportURL=https://github.com/jw7997/pedestal-rf/issues
DefaultDirName={autopf}\Pedestal RF
DefaultGroupName=Pedestal RF
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir=..\dist
OutputBaseFilename=Pedestal-RF-{#AppVersion}-windows-x64-setup
SetupIconFile=..\assets\brand\pedestal-rf.ico
UninstallDisplayIcon={app}\Pedestal RF.exe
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
Source: "..\dist\Pedestal RF\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Pedestal RF"; Filename: "{app}\Pedestal RF.exe"
Name: "{group}\{cm:UninstallProgram,Pedestal RF}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Pedestal RF"; Filename: "{app}\Pedestal RF.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Pedestal RF.exe"; Description: "{cm:LaunchProgram,Pedestal RF}"; Flags: nowait postinstall skipifsilent
