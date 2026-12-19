using UnrealBuildTool;
public class MicroduckSleighTarget : TargetRules
{
	public MicroduckSleighTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Game;
		DefaultBuildSettings = BuildSettingsVersion.V7;
		IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_8;
		ExtraModuleNames.Add("MicroduckSleigh");
	}
}
