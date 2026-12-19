#include "SleighGame.h"
#include "Components/StaticMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/PointLightComponent.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/SkyLightComponent.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Components/PostProcessComponent.h"
#include "Engine/StaticMesh.h"
#include "Engine/TextureCube.h"
#include "Materials/MaterialInterface.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

static FString DataDir() { return FPaths::ProjectContentDir() / TEXT("Data/"); }
static FVector V3(const TSharedPtr<FJsonValue>& V) { const TArray<TSharedPtr<FJsonValue>>& A = V->AsArray(); return FVector(A[0]->AsNumber(), A[1]->AsNumber(), A.Num() > 2 ? A[2]->AsNumber() : 0.); }

ASleighWorld::ASleighWorld() { PrimaryActorTick.bCanEverTick = true; RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root")); RootComponent->SetMobility(EComponentMobility::Static); }

UStaticMesh* ASleighWorld::Mesh(const FString& Name)
{
	UStaticMesh* M = LoadObject<UStaticMesh>(nullptr, *FString::Printf(TEXT("/Game/Sleigh/Meshes/%s.%s"), *Name, *Name));
	if (!M) UE_LOG(LogTemp, Error, TEXT("SLEIGH missing mesh %s"), *Name);
	return M;
}

UStaticMeshComponent* ASleighWorld::Add(const FString& MeshName, const FTransform& T, bool bMovable)
{
	UStaticMeshComponent* C = NewObject<UStaticMeshComponent>(this); C->SetMobility(bMovable ? EComponentMobility::Movable : EComponentMobility::Static);
	C->SetStaticMesh(Mesh(MeshName)); C->SetCollisionEnabled(ECollisionEnabled::NoCollision); C->SetWorldTransform(T); C->SetupAttachment(RootComponent); C->SetUsingAbsoluteLocation(true); C->SetUsingAbsoluteRotation(true); C->SetUsingAbsoluteScale(true); C->RegisterComponent(); C->SetWorldTransform(T);
	return C;
}

void ASleighWorld::BeginPlay()
{
	Super::BeginPlay();
	FString S; FFileHelper::LoadFileToString(S, *(DataDir() + TEXT("layout.json"))); TSharedPtr<FJsonObject> J; FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(S), J);
	if (!J) { UE_LOG(LogTemp, Fatal, TEXT("SLEIGH layout.json missing")); return; }
	for (auto& V : J->GetArrayField(TEXT("path"))) Path.Add(FVector2D(V3(V)));
	Length = J->GetNumberField(TEXT("length")); Half = J->GetNumberField(TEXT("half")); HN = int32(J->GetNumberField(TEXT("hn"))); HE = J->GetNumberField(TEXT("hext"));
	TArray<uint8> B; FFileHelper::LoadFileToArray(B, *(DataDir() + TEXT("height.bin"))); Heights.SetNumUninitialized(HN * HN); FMemory::Memcpy(Heights.GetData(), B.GetData(), FMath::Min<int64>(B.Num(), Heights.Num() * 4));

	TMap<FString, TArray<FTransform>> Batch;
	for (auto& V : J->GetArrayField(TEXT("inst"))) { auto O = V->AsObject(); FVector P = V3(O->TryGetField(TEXT("p"))); Batch.FindOrAdd(O->GetStringField(TEXT("mesh"))).Add(FTransform(FRotator(0, -O->GetNumberField(TEXT("rz")), 0), ToUE(P.X, P.Y, P.Z), FVector(O->GetNumberField(TEXT("s"))))); }
	B.Reset(); FFileHelper::LoadFileToArray(B, *(DataDir() + TEXT("trees.bin"))); const uint8* Q = B.GetData(); int32 N = 0; FMemory::Memcpy(&N, Q, 4); Q += 4;
	for (int32 k = 0; k < N; ++k)
	{
		FString Name = ANSI_TO_TCHAR((const char*)Q); Q += 64; int32 C = 0; FMemory::Memcpy(&C, Q, 4); Q += 4; TArray<FTransform>& A = Batch.FindOrAdd(Name); A.Reserve(C);
		for (int32 i = 0; i < C; ++i, Q += 48) { const float* F = (const float*)Q; FMatrix M(FPlane(F[0], F[1], F[2], 0), FPlane(F[3], F[4], F[5], 0), FPlane(F[6], F[7], F[8], 0), FPlane(F[9], F[10], F[11], 1)); A.Add(FTransform(M)); }
	}
	for (auto& K : Batch)
	{
		UInstancedStaticMeshComponent* C = NewObject<UInstancedStaticMeshComponent>(this); C->SetMobility(EComponentMobility::Static); C->SetStaticMesh(Mesh(K.Key)); C->SetCollisionEnabled(ECollisionEnabled::NoCollision); C->SetupAttachment(RootComponent);
		// twigs under the needles add nothing to reflections or bounce light, so rays skip them
		if (K.Key.Contains(TEXT("_branch"))) C->SetVisibleInRayTracing(K.Key.EndsWith(TEXT("jEI")) || K.Key.EndsWith(TEXT("pR3")) || K.Key.EndsWith(TEXT("branchL")) || K.Key.EndsWith(TEXT("wdn")));
		C->RegisterComponent(); C->AddInstances(K.Value, false, false);
	}
	for (int32 i = 0; i < 4; ++i) for (int32 j = 0; j < 4; ++j) Add(FString::Printf(TEXT("Ground_%d%d"), i, j), FTransform::Identity, false);
	for (const TCHAR* M : { TEXT("GroundFar"), TEXT("Wires"), TEXT("Rails"), TEXT("Ties") }) Add(M, FTransform::Identity, false);

	for (auto& V : J->GetArrayField(TEXT("lights")))
	{
		auto O = V->AsObject(); FVector P = V3(O->TryGetField(TEXT("p"))), C = V3(O->TryGetField(TEXT("c"))); UPointLightComponent* L = NewObject<UPointLightComponent>(this); L->SetMobility(EComponentMobility::Movable); L->SetupAttachment(RootComponent);
		L->SetIntensityUnits(ELightUnits::Candelas); L->SetIntensity(O->GetNumberField(TEXT("i"))); L->SetLightColor(FLinearColor(C.X, C.Y, C.Z)); L->SetAttenuationRadius(O->GetNumberField(TEXT("r")) * 400.f); L->SetSourceRadius(9); L->SetCastShadows(true); L->RegisterComponent(); L->SetWorldLocation(ToUE(P.X, P.Y, P.Z)); Lights.Add(L); LightBase.Add(O->GetNumberField(TEXT("i")));
	}
	for (auto& V : J->GetArrayField(TEXT("anim")))
	{
		auto O = V->AsObject(); FAnim A; FVector P = V3(O->TryGetField(TEXT("p"))); A.P = FVector2D(P); A.Yaw = O->GetNumberField(TEXT("rz")); A.Base = FTransform(FRotator(0, -A.Yaw, 0), ToUE(P.X, P.Y, P.Z), FVector(O->GetNumberField(TEXT("s")))); int32 Id = int32(O->GetNumberField(TEXT("id"))); A.Phase = Anims.Num() * 1.7;
		if (O->GetStringField(TEXT("kind")) == TEXT("dog")) { A.Kind = 1; for (const TCHAR* X : { TEXT("body"), TEXT("extra"), TEXT("head"), TEXT("tail") }) A.Parts.Add(Add(FString::Printf(TEXT("Dog%d_%s"), Id, X), A.Base, true)); }
		else A.Parts.Add(Add(FString::Printf(TEXT("Peng%d"), Id), A.Base, true));
		Anims.Add(A);
	}
	for (auto& V : J->GetArrayField(TEXT("rail"))) Rail.Add(V3(V));
	RailS.Add(0); for (int32 i = 0; i < Rail.Num(); ++i) RailS.Add(RailS.Last() + FVector::Dist(Rail[i], Rail[(i + 1) % Rail.Num()]));
	for (const TCHAR* M : { TEXT("TrainL"), TEXT("TrainC0"), TEXT("TrainC1"), TEXT("TrainC2"), TEXT("TrainC3") }) TrainCars.Add(Add(M, FTransform::Identity, true));
	for (auto& V : J->GetArrayField(TEXT("gifts"))) { FVector P = V3(V); Gifts.Add(FVector2D(P)); GiftOn.Add(true); GiftMesh.Add(Add(FString::Printf(TEXT("Gift%d"), (Gifts.Num() * 5) % 12), FTransform(ToUE(P.X, P.Y, P.Z + .05)), true)); }

	// night sky, moon, haze and grade
	UStaticMeshComponent* Sky = NewObject<UStaticMeshComponent>(this); Sky->SetMobility(EComponentMobility::Movable); Sky->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Sphere.Sphere"))); Sky->SetMaterial(0, LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Sleigh/Materials/M_Sky.M_Sky"))); Sky->SetCollisionEnabled(ECollisionEnabled::NoCollision); Sky->SetCastShadow(false); Sky->SetVisibleInRayTracing(false); Sky->bAffectDynamicIndirectLighting = false; Sky->SetupAttachment(RootComponent); Sky->SetWorldScale3D(FVector(2400)); Sky->RegisterComponent();
	USkyLightComponent* SL = NewObject<USkyLightComponent>(this); SL->SetMobility(EComponentMobility::Movable); SL->SourceType = SLS_SpecifiedCubemap; SL->Cubemap = LoadObject<UTextureCube>(nullptr, TEXT("/Game/Sleigh/Textures/night.night")); SL->bLowerHemisphereIsBlack = false; SL->Intensity = 2.2f; SL->SetupAttachment(RootComponent); SL->RegisterComponent();
	UDirectionalLightComponent* Moon = NewObject<UDirectionalLightComponent>(this); Moon->SetMobility(EComponentMobility::Movable); Moon->Intensity = 1.1f; Moon->LightColor = FColor(150, 182, 255); Moon->LightSourceAngle = .8f; Moon->DynamicShadowDistanceMovableLight = 30000; Moon->SetupAttachment(RootComponent); Moon->RegisterComponent(); Moon->SetWorldRotation(FRotator(-34, 52, 0));
	UExponentialHeightFogComponent* Fog = NewObject<UExponentialHeightFogComponent>(this); Fog->SetMobility(EComponentMobility::Movable); Fog->FogDensity = .010f; Fog->FogHeightFalloff = .06f; Fog->SetFogInscatteringColor(FLinearColor(.045f, .075f, .17f)); Fog->StartDistance = 1500; Fog->SetupAttachment(RootComponent); Fog->RegisterComponent();
	UPostProcessComponent* PP = NewObject<UPostProcessComponent>(this); PP->bUnbound = true; FPostProcessSettings& G = PP->Settings;
	G.bOverride_AutoExposureMethod = true; G.AutoExposureMethod = AEM_Manual; G.bOverride_AutoExposureApplyPhysicalCameraExposure = true; G.AutoExposureApplyPhysicalCameraExposure = false; G.bOverride_AutoExposureBias = true; G.AutoExposureBias = 0.6f;
	G.bOverride_BloomIntensity = true; G.BloomIntensity = .9f; G.bOverride_BloomThreshold = true; G.BloomThreshold = 1.2f; G.bOverride_VignetteIntensity = true; G.VignetteIntensity = .35f; G.bOverride_MotionBlurAmount = true; G.MotionBlurAmount = .25f; G.bOverride_LensFlareIntensity = true; G.LensFlareIntensity = 0;
	G.bOverride_DynamicGlobalIlluminationMethod = true; G.DynamicGlobalIlluminationMethod = EDynamicGlobalIlluminationMethod::Lumen; G.bOverride_ReflectionMethod = true; G.ReflectionMethod = EReflectionMethod::Lumen; G.bOverride_ColorSaturation = true; G.ColorSaturation = FVector4(1.06, 1.06, 1.06, 1);
	PP->SetupAttachment(RootComponent); PP->RegisterComponent();
	UE_LOG(LogTemp, Display, TEXT("SLEIGH world ready: %d mesh groups, %d lights, %d characters, track %.1f m"), Batch.Num(), Lights.Num(), Anims.Num(), Length);
}

double ASleighWorld::Height(double X, double Y) const
{
	double U = FMath::Clamp((X + HE) / (2 * HE) * (HN - 1), 0., HN - 1.001), V = FMath::Clamp((Y + HE) / (2 * HE) * (HN - 1), 0., HN - 1.001); int32 I = int32(U), K = int32(V); U -= I; V -= K; auto H = [&](int32 a, int32 b) { return double(Heights[a * HN + b]); };
	return FMath::Lerp(FMath::Lerp(H(I, K), H(I + 1, K), U), FMath::Lerp(H(I, K + 1), H(I + 1, K + 1), U), V);
}
FVector2D ASleighWorld::PathDir(int32 I) const { int32 N = Path.Num(); return (Path[(I + 1) % N] - Path[(I + N - 1) % N]).GetSafeNormal(); }
FVector2D ASleighWorld::PathAt(double S) const { int32 N = Path.Num(); double U = FMath::Fmod(FMath::Fmod(S, Length) + Length, Length) / Length * N; int32 I = int32(U) % N; return FMath::Lerp(Path[I], Path[(I + 1) % N], U - FMath::FloorToDouble(U)); }
double ASleighWorld::Nearest(const FVector2D& P, int32& Index) const
{
	double Bd = 1e9; for (int32 i = 0; i < Path.Num(); ++i) { double D = FVector2D::DistSquared(P, Path[i]); if (D < Bd) { Bd = D; Index = i; } }
	FVector2D T = PathDir(Index), O = P - Path[Index]; return O.X * -T.Y + O.Y * T.X;
}
void ASleighWorld::SetGift(int32 I, bool bOn) { GiftOn[I] = bOn; GiftMesh[I]->SetVisibility(bOn); }
FTransform ASleighWorld::RailAt(double S) const
{
	double L = RailS.Last(); S = FMath::Fmod(FMath::Fmod(S, L) + L, L); int32 I = FMath::Clamp(Algo::UpperBound(RailS, S) - 1, 0, Rail.Num() - 1); const FVector A = Rail[I], B = Rail[(I + 1) % Rail.Num()]; double F = (S - RailS[I]) / FMath::Max(1e-6, RailS[I + 1] - RailS[I]); FVector P = FMath::Lerp(A, B, F); P.Z += .004;
	FVector C = Rail[(I + 2) % Rail.Num()]; FVector D = FMath::Lerp(B - A, C - B, F); return FTransform(FRotationMatrix::MakeFromXZ(FVector(D.X, -D.Y, D.Z), FVector::UpVector).ToQuat(), ToUE(P.X, P.Y, P.Z));
}

void ASleighWorld::Tick(float Dt)
{
	Super::Tick(Dt); Clock += Dt; const double BT = 60. / 126.;
	for (int32 k = 0; k < TrainCars.Num(); ++k) TrainCars[k]->SetWorldTransform(RailAt(Clock * .55 - (k ? .125 + .112 * (k - 1) : 0)));
	for (int32 k = 0; k < GiftMesh.Num(); ++k) if (GiftOn[k]) { const FVector2D P = Gifts[k]; double H = Height(P.X, P.Y); GiftMesh[k]->SetWorldTransform(FTransform(FRotator(0, Clock * 70 + k * 40, 8 * FMath::Sin(Clock * 2 + k)), ToUE(P.X, P.Y, H + .055 + .015 * FMath::Sin(Clock * 3 + k)), FVector(1.25))); }
	for (FAnim& A : Anims)
	{
		if (A.Kind == 0) { double B = Clock / BT + A.Phase, H = FMath::Abs(FMath::Sin(PI * B / 2)); FTransform L(FRotator(0, 0, 7 * FMath::Sin(PI * B / 2)), FVector(0, 0, .032 * H * 400)); A.Parts[0]->SetWorldTransform(L * A.Base); continue; }
		FVector2D D = SleighPos - A.P; double Yw = FMath::UnwindDegrees(FMath::RadiansToDegrees(FMath::Atan2(D.Y, D.X)) - A.Yaw); Yw = D.Size() < 5 ? FMath::Clamp(Yw * .8, -48., 48.) : 12 * FMath::Sin(Clock * .5 + A.Phase);
		FTransform Hd(FRotator(3 + 2 * FMath::Sin(Clock * 1.3 + A.Phase), -Yw, 5 * FMath::Sin(Clock * .9 + A.Phase)), FVector(.018, 0, .196) * 400), Tl(FRotator(0, 32 * FMath::Sin(Clock * 13 + A.Phase), 0), FVector(-.122, 0, .046) * 400);
		A.Parts[2]->SetWorldTransform(Hd * A.Base); A.Parts[3]->SetWorldTransform(Tl * A.Base);
	}
	for (int32 k = 0; k < Lights.Num(); ++k) Lights[k]->SetIntensity(LightBase[k] * (1 + .09 * FMath::Sin(Clock * 11 + k * 2) + .06 * FMath::Sin(Clock * 17.3 + k)));
}
