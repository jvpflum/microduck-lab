using UnrealBuildTool;
public class MicroduckSleighEditorTarget : TargetRules
{
	public MicroduckSleighEditorTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Editor;
		DefaultBuildSettings = BuildSettingsVersion.V7;
		IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_8;
		ExtraModuleNames.Add("MicroduckSleigh");
	}
}
