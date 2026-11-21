; Cipanion Windows Installer Script (Inno Setup 6)
; Copyright (c) 2026 Ahmad Faiz (faiz@tapirusdb.com) - Tapirus Tech Lab
; Builds a 1-click Windows x86_64 installer (supports both per-user and admin installs).

#define MyAppName "Cipanion"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "Tapirus Tech Lab (Ahmad Faiz)"
#define MyAppURL "https://tapirusdb.com/cipanion"
#define MyAppExeName "cipanion.exe"
#define MyStudioExeName "cipanion-studio.exe"

[Setup]
AppId={{8D6B4F9A-1B3C-4C2E-9F51-62A4C19B7E01}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
LicenseFile=..\..\LICENSE
OutputDir=..\..\dist
OutputBaseFilename=Cipanion-{#MyAppVersion}-Windows-x86_64-setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesEnvironment=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "addpath"; Description: "Add Cipanion to PATH (recommended for CLI and Studio)"; GroupDescription: "System Integration:"
Name: "desktopicon"; Description: "Create a desktop shortcut for Cipanion CLI"; GroupDescription: "Additional icons:"; Flags: unchecked

[Files]
Source: "..\..\target\release\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\crates\cipanion-desktop\target\release\{#MyStudioExeName}"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\Cipanion Studio (Desktop App)"; Filename: "{app}\{#MyStudioExeName}"; WorkingDir: "{app}"
Name: "{group}\Cipanion Studio (Eco Low-RAM Mode)"; Filename: "{app}\{#MyStudioExeName}"; Parameters: "--profile eco"; WorkingDir: "{app}"
Name: "{group}\Cipanion Studio (Web Browser Fallback)"; Filename: "{app}\{#MyAppExeName}"; Parameters: "ui"; WorkingDir: "{app}"
Name: "{group}\Cipanion Hardware Profile"; Filename: "cmd.exe"; Parameters: "/K """"{app}\{#MyAppExeName}"" hw"""; WorkingDir: "{app}"
Name: "{group}\Cipanion CLI Help"; Filename: "cmd.exe"; Parameters: "/K """"{app}\{#MyAppExeName}"""""; WorkingDir: "{app}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Cipanion Studio"; Filename: "{app}\{#MyStudioExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Tasks: addpath; Check: NeedsAddPath(ExpandConstant('{app}'))

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_AUTO, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + UpperCase(Param) + ';', ';' + UpperCase(OrigPath) + ';') = 0;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  OrigPath, AppDir, NewPath: string;
  P: Integer;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    if RegQueryStringValue(HKEY_AUTO, 'Environment', 'Path', OrigPath) then
    begin
      AppDir := ExpandConstant('{app}');
      P := Pos(';' + UpperCase(AppDir), UpperCase(OrigPath));
      if P > 0 then
      begin
        NewPath := OrigPath;
        Delete(NewPath, P, Length(AppDir) + 1);
        RegWriteExpandStringValue(HKEY_AUTO, 'Environment', 'Path', NewPath);
      end;
    end;
  end;
end;
