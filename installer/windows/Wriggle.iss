; Inno Setup script — per-user install (no admin rights), Start menu entry, optional desktop shortcut.
; Built by the GitHub workflow:
;   iscc /DAppVersion=1.2.3 /DNumVersion=1.2.3 /DSourceDir=dist\Wriggle /DOutputDir=release installer\windows\Wriggle.iss
#ifndef AppVersion
  #define AppVersion "0.0.0-dev"
#endif
#ifndef NumVersion
  #define NumVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\Wriggle"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\release"
#endif
#define AppName "Wriggle"
#define AppTitle "Wriggle"
#define AppExe "Wriggle.exe"

[Setup]
AppId={{18EB6C04-B6C4-4992-B9EA-86C15FC860EE}
AppName={#AppTitle}
AppVersion={#AppVersion}
AppVerName={#AppTitle} {#AppVersion}
AppPublisher=Gergely Szarka
AppPublisherURL=https://github.com/jerjely/Wriggle
AppSupportURL=https://github.com/jerjely/Wriggle/issues
VersionInfoVersion={#NumVersion}
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppTitle}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir={#OutputDir}
OutputBaseFilename={#AppName}-{#AppVersion}-Windows-setup
SetupIconFile=..\..\wormtrack\resources\icon.ico
UninstallDisplayIcon={app}\{#AppExe}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\..\LICENSE
; an update closes the running Wriggle first (Wriggle also closes itself before starting it)
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppTitle}"; Filename: "{app}\{#AppExe}"
Name: "{group}\Uninstall {#AppTitle}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\{#AppTitle}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
; normal install: the "Launch Wriggle" tick box at the end
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppTitle}}"; Flags: nowait postinstall skipifsilent
; silent update started by Wriggle's "Update now" (/RESTARTAPP): start Wriggle again by itself.
; Only then - a plain silent install (e.g. the build test) must not leave Wriggle running.
Filename: "{app}\{#AppExe}"; Flags: nowait; Check: RestartAfterUpdate

[InstallDelete]
; remove files of an older version before copying the new one
Type: filesandordirs; Name: "{app}\_internal"

[Code]
function RestartAfterUpdate: Boolean;
begin
  Result := WizardSilent and (Pos('/RESTARTAPP', Uppercase(GetCmdTail)) > 0);
end;
