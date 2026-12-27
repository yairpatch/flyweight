; Flyweight Desktop installer for Windows (Inno Setup 6).
;
; Built by tools/build_desktop.py --installer, which passes:
;   /DAppVersion=0.26.0  /DSourceDir=<the PyInstaller bundle>  /DOutputDir=<dist>
;
; A per-user install: no administrator prompt, nothing outside the user's own
; folders, and an entry in Settings > Apps for uninstalling.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\Flyweight"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

[Setup]
AppId={{6F1C2B7E-3D9A-4E52-9B57-0F4E1C7A9D21}
AppName=Flyweight
AppVersion={#AppVersion}
AppVerName=Flyweight {#AppVersion}
AppPublisher=Flyweight
AppPublisherURL=https://github.com/yairpatch/flyweight
AppSupportURL=https://github.com/yairpatch/flyweight/issues
AppUpdatesURL=https://github.com/yairpatch/flyweight/releases
DefaultDirName={localappdata}\Programs\Flyweight
DefaultGroupName=Flyweight
DisableProgramGroupPage=yes
DisableDirPage=auto
DisableReadyPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#OutputDir}
OutputBaseFilename=Flyweight-Setup-windows-x86_64
SetupIconFile=..\icons\flyweight.ico
UninstallDisplayIcon={app}\Flyweight.exe
UninstallDisplayName=Flyweight
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; A running Flyweight holds its files open; offer to close it on upgrade.
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; An upgrade replaces the bundle wholesale: stale modules from an older
; version must not shadow the new ones.
Type: filesandordirs; Name: "{app}\_internal"

[Icons]
Name: "{autoprograms}\Flyweight"; Filename: "{app}\Flyweight.exe"; Comment: "Run AI models on this computer"
Name: "{autodesktop}\Flyweight"; Filename: "{app}\Flyweight.exe"; Tasks: desktopicon; Comment: "Run AI models on this computer"

[Run]
Filename: "{app}\Flyweight.exe"; Description: "Launch Flyweight"; Flags: nowait postinstall skipifsilent
; An update started from the app: open it again.
Filename: "{app}\Flyweight.exe"; Flags: nowait; Check: IsAppUpdate

[UninstallDelete]
; The GPU support Flyweight downloaded (in %LOCALAPPDATA%\Flyweight). Settings
; in %APPDATA%\flyweight and the user's models are left alone.
Type: filesandordirs; Name: "{localappdata}\Flyweight"

[Code]
// The app's update button (app_update.py) runs this installer with /SILENT and
// /UPDATEPID=<its process id>, then closes. Its files are free once it has.
const
  SYNCHRONIZE = $00100000;

function OpenProcess(Access: DWORD; Inherit: BOOL; Pid: DWORD): THandle;
  external 'OpenProcess@kernel32.dll stdcall';
function WaitForSingleObject(Handle: THandle; Milliseconds: DWORD): DWORD;
  external 'WaitForSingleObject@kernel32.dll stdcall';
function CloseHandle(Handle: THandle): BOOL;
  external 'CloseHandle@kernel32.dll stdcall';

function IsAppUpdate: Boolean;
begin
  Result := ExpandConstant('{param:UPDATEPID|}') <> '';
end;

function InitializeSetup: Boolean;
var
  App: THandle;
begin
  Result := True;
  if not IsAppUpdate then Exit;
  App := OpenProcess(SYNCHRONIZE, False, StrToIntDef(ExpandConstant('{param:UPDATEPID|0}'), 0));
  if App <> 0 then
  begin
    WaitForSingleObject(App, 60000);
    CloseHandle(App);
  end;
end;
