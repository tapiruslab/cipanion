; Cipanion Windows Installer Script (Inno Setup 6)
; Copyright (c) 2026 Ahmad Faiz (faiz@tapirusdb.com) - Tapirus Tech Lab
; Builds a 1-click Windows x86_64 installer (supports both per-user and admin installs).

#define MyAppName "Cipanion"
#ifndef MyAppVersion
  #define MyAppVersion "0.3.12"
#endif
#define MyAppPublisher "Tapirus Tech Lab"
#define MyAppCopyright "Copyright (c) 2026 Tapirus Tech Lab · Created by Ahmad Faiz"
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
AppCopyright={#MyAppCopyright}
VersionInfoCompany={#MyAppPublisher}
VersionInfoCopyright={#MyAppCopyright}
SetupIconFile=cipanion.ico
UninstallDisplayIcon={app}\{#MyStudioExeName}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
LicenseFile=..\..\LICENSE
OutputDir=..\..\dist
OutputBaseFilename=Cipanion-Studio-{#MyAppVersion}-Windows-x86_64-setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesEnvironment=yes
ChangesAssociations=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "addpath"; Description: "Add Cipanion to PATH (recommended for CLI and Studio)"; GroupDescription: "System Integration:"
Name: "autostart"; Description: "Start Cipanion background engine automatically when you sign in to Windows"; GroupDescription: "System Integration:"
Name: "desktopicon"; Description: "Create a desktop shortcut for Cipanion Studio"; GroupDescription: "Additional icons:"
Name: "assocgguf"; Description: "Open .gguf model files with Cipanion Studio on double-click"; GroupDescription: "System Integration:"; Flags: unchecked

[Files]
Source: "..\..\target\release\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\crates\cipanion-desktop\target\release\{#MyStudioExeName}"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "Start-Cipanion-Studio.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "Start-Cipanion-Eco-LowRAM.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "Start-Cipanion-Background.vbs"; DestDir: "{app}"; Flags: ignoreversion
Source: "README.txt"; DestDir: "{app}"; Flags: ignoreversion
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
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "CipanionEngine"; ValueData: """{sys}\wscript.exe"" //B ""{app}\Start-Cipanion-Background.vbs"""; Flags: uninsdeletevalue; Tasks: autostart
Root: HKCU; Subkey: "Software\Classes\cipanion"; ValueType: string; ValueName: ""; ValueData: "URL:Cipanion Local Engine Protocol"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\cipanion"; ValueType: string; ValueName: "URL Protocol"; ValueData: ""
Root: HKCU; Subkey: "Software\Classes\cipanion\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExeName},0"
Root: HKCU; Subkey: "Software\Classes\cipanion\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{sys}\wscript.exe"" //B ""{app}\Start-Cipanion-Background.vbs"""
Root: HKA; Subkey: "Software\Classes\.gguf"; ValueType: string; ValueName: ""; ValueData: "Cipanion.GGUFModel"; Flags: uninsdeletevalue; Tasks: assocgguf
Root: HKA; Subkey: "Software\Classes\Cipanion.GGUFModel"; ValueType: string; ValueName: ""; ValueData: "GGUF AI Model (Cipanion Studio)"; Flags: uninsdeletekey; Tasks: assocgguf
Root: HKA; Subkey: "Software\Classes\Cipanion.GGUFModel\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyStudioExeName},0"; Tasks: assocgguf
Root: HKA; Subkey: "Software\Classes\Cipanion.GGUFModel\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyStudioExeName}"" ""%1"""; Tasks: assocgguf

[Run]
Filename: "{app}\{#MyStudioExeName}"; Description: "Launch Cipanion Studio"; Flags: nowait postinstall skipifsilent skipifdoesntexist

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
