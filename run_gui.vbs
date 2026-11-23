' Same as the desktop shortcut: start the GUI without a console window.
Option Explicit
Dim sh, fso, root, candidates, i, pythonw, cmd
Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
root = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = root

candidates = Array( _
  sh.ExpandEnvironmentStrings("%USERPROFILE%") & "\miniconda3\envs\tomo\pythonw.exe", _
  sh.ExpandEnvironmentStrings("%USERPROFILE%") & "\anaconda3\envs\tomo\pythonw.exe", _
  sh.ExpandEnvironmentStrings("%USERPROFILE%") & "\miniforge3\envs\tomo\pythonw.exe", _
  "C:\ProgramData\miniconda3\envs\tomo\pythonw.exe")

pythonw = ""
For i = 0 To UBound(candidates)
  If fso.FileExists(candidates(i)) Then
    pythonw = candidates(i)
    Exit For
  End If
Next

If pythonw = "" Then
  pythonw = "pythonw.exe"
End If

cmd = """" & pythonw & """ app\workbench.py 8765 --open-browser"
sh.Run cmd, 0, False
