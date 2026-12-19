using UnrealBuildTool;
public class MicroduckSleigh : ModuleRules
{
	public MicroduckSleigh(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "InputCore", "Slate", "SlateCore", "Json", "ProceduralMeshComponent", "RenderCore", "RHI", "DLSSBlueprint" });
	}
}
