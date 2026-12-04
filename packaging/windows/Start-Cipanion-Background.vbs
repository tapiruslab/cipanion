Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
exe = dir & "\cipanion.exe"
If fso.FileExists(exe) Then
    sh.Run Chr(34) & exe & Chr(34) & " serve --port 11434", 0, False
End If
