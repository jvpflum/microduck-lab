#include "SleighGame.h"
#include "Camera/CameraComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/PointLightComponent.h"
#include "Components/AudioComponent.h"
#include "ProceduralMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Engine/Canvas.h"
#include "CanvasItem.h"
#include "Misc/CoreDelegates.h"
#include "Misc/ConfigCacheIni.h"
#include "Engine/Font.h"
#include "UObject/ConstructorHelpers.h"
#include "Framework/Application/SlateApplication.h"
#include "Fonts/FontMeasure.h"
#include "Styling/CoreStyle.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/PlayerController.h"
#include "HAL/IConsoleManager.h"
#include "Kismet/GameplayStatics.h"
#include "Materials/MaterialInterface.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Sound/SoundBase.h"
#include "UnrealClient.h"
#include "DLSSLibrary.h"

static constexpr int32 NL = 15, PN = 51, NS = 160, RUTS = 900, PUFFS = 420;
static void LoadTable(const TCHAR* File, TArray<FTransform>& Out)
{
	TArray<uint8> B; FFileHelper::LoadFileToArray(B, *(FPaths::ProjectContentDir() / TEXT("Data") / File)); const float* F = (const float*)B.GetData();
	for (int32 i = 0; i < B.Num() / 48; ++i, F += 12) { FTransform T(FMatrix(FPlane(F[0], F[1], F[2], 0), FPlane(F[3], F[4], F[5], 0), FPlane(F[6], F[7], F[8], 0), FPlane(F[9], F[10], F[11], 1))); T.NormalizeRotation(); Out.Add(T); }
}
static void SetCVar(const TCHAR* N, float V) { if (IConsoleVariable* C = IConsoleManager::Get().FindConsoleVariable(N)) C->Set(V, ECVF_SetByGameSetting); }
static FVector Hd(const FVector2D& D, double Z = 0) { return FVector(D.X, -D.Y, Z); }

ASleighPawn::ASleighPawn() { PrimaryActorTick.bCanEverTick = true; RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root")); Cam = CreateDefaultSubobject<UCameraComponent>(TEXT("Cam")); Cam->SetupAttachment(RootComponent); Cam->SetUsingAbsoluteLocation(true); Cam->SetUsingAbsoluteRotation(true); Cam->SetFieldOfView(72); AutoPossessPlayer = EAutoReceiveInput::Player0; }

const TCHAR* ASleighPawn::DlssName(int32 M) { static const TCHAR* N[] = { TEXT("DLSS Quality"), TEXT("DLSS Balanced"), TEXT("DLSS Performance"), TEXT("DLAA (native)"), TEXT("DLSS off") }; return N[M]; }

void ASleighPawn::ApplyGraphics()
{
	static const float Pct[] = { 66.7f, 58.f, 50.f, 100.f, 100.f }; const bool bOn = DlssMode < 4 && UDLSSLibrary::IsDLSSSupported(); UDLSSLibrary::EnableDLSS(bOn); if (UDLSSLibrary::IsDLSSRRSupported()) UDLSSLibrary::EnableDLSSRR(bOn && bRT); SetCVar(TEXT("r.ScreenPercentage"), Pct[DlssMode]);
	SetCVar(TEXT("r.Lumen.HardwareRayTracing"), bRT ? 1 : 0); SetCVar(TEXT("r.MegaLights.Allow"), 1);
	UE_LOG(LogTemp, Display, TEXT("SLEIGH graphics: %s supported=%d enabled=%d RR supported=%d enabled=%d, ray tracing available=%d on=%d"), DlssName(DlssMode), UDLSSLibrary::IsDLSSSupported(), UDLSSLibrary::IsDLSSEnabled(), UDLSSLibrary::IsDLSSRRSupported(), UDLSSLibrary::IsDLSSRREnabled(), UDLSSLibrary::IsRayTracingAvailable(), bRT);
}

void ASleighPawn::BeginPlay()
{
	Super::BeginPlay(); for (TActorIterator<ASleighWorld> It(GetWorld()); It; ++It) World = *It; check(World); if (!World->HasActorBegunPlay()) World->DispatchBeginPlay();
	auto Part = [&](UStaticMesh* M, bool bShadow = true) { UStaticMeshComponent* C = NewObject<UStaticMeshComponent>(this); C->SetMobility(EComponentMobility::Movable); C->SetStaticMesh(M); C->SetCollisionEnabled(ECollisionEnabled::NoCollision); C->SetCastShadow(bShadow); C->SetupAttachment(RootComponent); C->SetUsingAbsoluteLocation(true); C->SetUsingAbsoluteRotation(true); C->SetUsingAbsoluteScale(true); C->RegisterComponent(); return C; };
	static const TCHAR* LN[NL] = { TEXT("trunk"), TEXT("left_hip_yaw"), TEXT("left_hip_roll"), TEXT("left_hip_pitch"), TEXT("left_knee"), TEXT("left_ankle"), TEXT("neck_pitch"), TEXT("head_pitch"), TEXT("head_yaw"), TEXT("head_roll"), TEXT("right_hip_yaw"), TEXT("right_hip_roll"), TEXT("right_hip_pitch"), TEXT("right_knee"), TEXT("right_ankle") };
	for (int32 k = 0; k < 5; ++k) for (const TCHAR* L : LN) Links.Add(Part(ASleighWorld::Mesh(FString::Printf(TEXT("Duck%d_%s"), k, L))));
	for (const TCHAR* L : LN) SantaLinks.Add(Part(ASleighWorld::Mesh(FString::Printf(TEXT("Santa_%s"), L))));
	LoadTable(TEXT("ducks.bin"), DuckTab); LoadTable(TEXT("santa.bin"), SantaTab); Sleigh = Part(ASleighWorld::Mesh(TEXT("Sleigh")));
	FString S; FFileHelper::LoadFileToString(S, *(FPaths::ProjectContentDir() / TEXT("Data/cargo.json"))); TArray<TSharedPtr<FJsonValue>> A; FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(S), A);
	for (auto& V : A) { auto O = V->AsObject(); auto& R = O->GetArrayField(TEXT("m")); FPlane Q[4]; for (int32 i = 0; i < 4; ++i) { auto& W = R[i]->AsArray(); Q[i] = FPlane(W[0]->AsNumber(), W[1]->AsNumber(), W[2]->AsNumber(), i == 3); } CargoRel.Add(FTransform(FMatrix(Q[0], Q[1], Q[2], Q[3]))); Cargo.Add(Part(ASleighWorld::Mesh(O->GetStringField(TEXT("mesh"))))); }
	RopeMesh = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cylinder.Cylinder")); UMaterialInterface* Leather = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Sleigh/Materials/MI_Leather.MI_Leather")); for (int32 i = 0; i < 12; ++i) { Ropes.Add(Part(RopeMesh)); Ropes.Last()->SetMaterial(0, Leather); }
	Snowfall = Part(ASleighWorld::Mesh(TEXT("Snowfall")), false); Snowfall->SetBoundsScale(6); Snowfall->SetVisibleInRayTracing(false); Snowfall->bAffectDynamicIndirectLighting = false;
	Spray = NewObject<UInstancedStaticMeshComponent>(this); Spray->SetMobility(EComponentMobility::Movable); Spray->SetStaticMesh(ASleighWorld::Mesh(TEXT("Puff"))); Spray->SetCollisionEnabled(ECollisionEnabled::NoCollision); Spray->SetCastShadow(false); Spray->SetVisibleInRayTracing(false); Spray->SetupAttachment(RootComponent); Spray->SetUsingAbsoluteLocation(true); Spray->SetUsingAbsoluteRotation(true); Spray->RegisterComponent();
	Puffs.SetNum(PUFFS); TArray<FTransform> Z; Z.Init(FTransform(FQuat::Identity, FVector(0, 0, -9000), FVector(.01)), PUFFS); Spray->AddInstances(Z, false, true);
	Ruts = NewObject<UProceduralMeshComponent>(this); Ruts->SetCollisionEnabled(ECollisionEnabled::NoCollision); Ruts->SetCastShadow(false); Ruts->SetupAttachment(RootComponent); Ruts->SetUsingAbsoluteLocation(true); Ruts->SetUsingAbsoluteRotation(true); Ruts->RegisterComponent(); RV.Init(FVector::ZeroVector, RUTS * 8); RN.Init(FVector::UpVector, RUTS * 8); RU.Init(FVector2D::ZeroVector, RUTS * 8);
	TArray<int32> I; for (int32 i = 0; i < RUTS * 2; ++i) { int32 b = i * 4; I.Append({ b, b + 1, b + 2, b, b + 2, b + 3, b, b + 2, b + 1, b, b + 3, b + 2 }); } Ruts->CreateMeshSection(0, RV, I, RN, RU, TArray<FColor>(), TArray<FProcMeshTangent>(), false); Ruts->SetMaterial(0, LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Sleigh/Materials/MI_Rut.MI_Rut"))); Ruts->SetBoundsScale(50);
	auto Lamp = [&](FLinearColor C, float In, float R) { UPointLightComponent* L = NewObject<UPointLightComponent>(this); L->SetMobility(EComponentMobility::Movable); L->SetIntensityUnits(ELightUnits::Candelas); L->SetIntensity(In); L->SetLightColor(C); L->SetAttenuationRadius(R); L->SetSourceRadius(4); L->SetupAttachment(RootComponent); L->SetUsingAbsoluteLocation(true); L->RegisterComponent(); return L; };
	NoseLight = Lamp(FLinearColor(1, .05, .02), 5, 420); SleighLight = Lamp(FLinearColor(1, .62, .30), 9, 900);
	if (USoundBase* M = LoadObject<USoundBase>(nullptr, TEXT("/Game/Sleigh/Audio/Music.Music"))) Music = UGameplayStatics::SpawnSound2D(this, M, .55f, 1, 0, nullptr, false, false);
	for (int32 k = 0; k < 5; ++k) Quacks.Add(LoadObject<USoundBase>(nullptr, *FString::Printf(TEXT("/Game/Sleigh/Audio/Quack%d.Quack%d"), k, k))); Chime = LoadObject<USoundBase>(nullptr, TEXT("/Game/Sleigh/Audio/Chime.Chime")); Whoosh = LoadObject<USoundBase>(nullptr, TEXT("/Game/Sleigh/Audio/Whoosh.Whoosh"));
	// the DLSS plug-in hangs while shutting down, so leave as soon as the engine has closed the world and sound
	static bool bBound = false; if (!bBound) { bBound = true; FCoreDelegates::OnEnginePreExit.AddLambda([] { UE_LOG(LogTemp, Display, TEXT("SLEIGH closing")); if (GConfig) GConfig->Flush(false); GLog->Flush(); FPlatformMisc::RequestExit(true); }); }
	bAuto = FParse::Param(FCommandLine::Get(), TEXT("autodrive")); FParse::Value(FCommandLine::Get(), TEXT("shotdir="), ShotDir); FString L; if (FParse::Value(FCommandLine::Get(), TEXT("shots="), L, false)) { TArray<FString> P; L.ParseIntoArray(P, TEXT(",")); for (auto& X : P) ShotT.Add(FCString::Atod(*X)); } FParse::Value(FCommandLine::Get(), TEXT("quitat="), QuitT); FParse::Value(FCommandLine::Get(), TEXT("dlss="), DlssMode); DlssMode = FMath::Clamp(DlssMode, 0, 4); if (FParse::Param(FCommandLine::Get(), TEXT("nort"))) bRT = false;
	ResetRun(); ApplyGraphics(); if (bAuto) { State = EState::Countdown; StateT = 0; }
}

void ASleighPawn::ResetRun()
{
	const double S0 = -.55; Lead = World->PathAt(S0); int32 I; World->Nearest(Lead, I); FVector2D D = World->PathDir(I); Head = FMath::Atan2(D.Y, D.X); Hist.Reset(); for (int32 k = 180; k >= 0; --k) Hist.Add(World->PathAt(S0 - k * .02));
	Speed = 0; Progress = 0; Lap = 1; Score = 0; Cheer = .35; RaceT = LapT = 0; LastIdx = I; bCam = false; YawRate = 0; for (int32 k = 0; k < World->Gifts.Num(); ++k) World->SetGift(k, true);
}

void ASleighPawn::Behind(double Back, FVector2D& P, FVector2D& D) const
{
	double L = FVector2D::Distance(Lead, Hist.Last()); FVector2D A = Lead, B = Hist.Last(); int32 i = Hist.Num() - 1;
	while (L < Back && i > 0) { --i; A = B; B = Hist[i]; L += FVector2D::Distance(A, B); }
	double Sg = FMath::Max(1e-9, FVector2D::Distance(A, B)); P = FMath::Lerp(B, A, FMath::Clamp((L - Back) / Sg, 0., 1.)); int32 f = FMath::Min(Hist.Num() - 1, i + 6), b = FMath::Max(0, i - 6); D = (Hist[f] - Hist[b]).GetSafeNormal(); if (D.IsNearlyZero()) D = FVector2D(FMath::Cos(Head), FMath::Sin(Head));
}

FTransform ASleighPawn::Ground(const FVector2D& P, const FVector2D& D, double L, double W) const
{
	const FVector2D N(-D.Y, D.X); auto H = [&](const FVector2D& Q) { return World->Height(Q.X, Q.Y); }; double F = H(P + D * L), B = H(P - D * L), Lf = H(P + N * W), R = H(P - N * W); double Z = FMath::Max(H(P), (F + B) * .5);
	FVector X = Hd(D, (F - B) / (2 * L)), Y = Hd(N, (Lf - R) / (2 * W)); FVector Up = FVector::CrossProduct(X, -Y).GetSafeNormal(); if (Up.Z < 0) Up = -Up; return FTransform(FRotationMatrix::MakeFromXZ(X, Up).ToQuat(), ASleighWorld::ToUE(P.X, P.Y, Z));
}

void ASleighPawn::Drive(double Dt, double Steer, double Gas)
{
	int32 I; double Off = World->Nearest(Lead, I), AOff = FMath::Abs(Off); const bool bDeep = AOff > World->Half; bBoost = bBoost && Cheer > 0 && Gas > 0; if (bBoost) Cheer = FMath::Max(0., Cheer - Dt * .30);
	double Max = bBoost ? 2.35 : 1.45; if (bDeep) Max *= .55; double Want = Gas > 0 ? Max * Gas : Gas < 0 ? 0 : 0; double Rate = Gas > 0 ? (bBoost ? 2.4 : 1.1) : Gas < 0 ? 3.2 : .55; if (Speed > Max) Rate = 2.2; Speed = FMath::FInterpConstantTo(Speed, Want, Dt, Rate);
	YawRate = FMath::FInterpTo(YawRate, Steer * FMath::Min(1.55, Speed * 1.75), Dt, 9.); Head += YawRate * Dt; Lead += FVector2D(FMath::Cos(Head), FMath::Sin(Head)) * Speed * Dt; Off = World->Nearest(Lead, I);
	const double Wall = World->Half + .10; if (FMath::Abs(Off) > Wall) { FVector2D T = World->PathDir(I), N(-T.Y, T.X); const double Sg = FMath::Sign(Off); Lead -= N * (Off - Sg * Wall); double Al = FMath::Atan2(T.Y, T.X); double Df = FMath::FindDeltaAngleRadians(Head, Al); if (FMath::Abs(Df) < PI * .6) Head += Df * FMath::Min(1., Dt * 4); if (Bump <= 0 && Speed > .5) { Bump = .5; Speed *= .7; } }
	if (FVector2D::DistSquared(Lead, Hist.Last()) > .0004) { Hist.Add(Lead); if (Hist.Num() > 400) Hist.RemoveAt(0, 100); }
	const int32 N = World->Path.Num(); int32 Dl = I - LastIdx; if (Dl > N / 2) Dl -= N; if (Dl < -N / 2) Dl += N; LastIdx = I; Progress += Dl * World->Length / N;
}

void ASleighPawn::Trail(const FVector2D& P, const FVector2D& N)
{
	if (FVector2D::Distance(P, RutLast) > .5) { RutLast = P; return; } if (FVector2D::Distance(P, RutLast) < .03) return;
	const FVector2D Q = RutLast, D = (P - Q).GetSafeNormal(), M(-D.Y, D.X); for (int32 s = 0; s < 2; ++s) { const double O = s ? .1 : -.1, W = .0085; int32 b = RutI * 8 + s * 4; auto V = [&](const FVector2D& A, double o) { FVector2D R = A + M * o; return ASleighWorld::ToUE(R.X, R.Y, World->Height(R.X, R.Y) + .0016); }; RV[b] = V(Q - D * .004, O - W); RV[b + 1] = V(Q - D * .004, O + W); RV[b + 2] = V(P, O + W); RV[b + 3] = V(P, O - W); }
	RutI = (RutI + 1) % RUTS; RutLast = P; Ruts->UpdateMeshSection(0, RV, RN, RU, TArray<FColor>(), TArray<FProcMeshTangent>());
}

void ASleighPawn::Place(double Dt)
{
	// the five ducks: recorded walk, played faster as the sleigh speeds up
	const double Cad = FMath::Min(Speed / .2332, 3.6); Phase = FMath::Fmod(Phase + Cad * Dt * PN, double(PN)); const double Walk = FMath::SmoothStep(0., .18, Speed); static const double BK[5] = { .61, .61, .31, .31, 0 }, SD[5] = { .105, -.105, .105, -.105, 0 }; FTransform Trunk[5];
	for (int32 k = 0; k < 5; ++k)
	{
		FVector2D P, D; Behind(BK[k], P, D); if (k == 4) D = FVector2D(FMath::Cos(Head), FMath::Sin(Head)); const FVector2D N(-D.Y, D.X); FTransform Gd = Ground(P + N * SD[k], D, .05, .04); Gd.AddToTranslation(FVector(0, 0, FMath::Abs(FMath::Sin(Phase / PN * 2 * PI * 2 + k)) * 3.5 * FMath::Clamp(Speed - .5, 0., 1.6)));
		double F = FMath::Fmod(Phase + k * 11.3, double(PN)); int32 i = int32(F) % PN, j = (i + 1) % PN; const FTransform* T = &DuckTab[k * (PN + 1) * NL];
		for (int32 l = 0; l < NL; ++l) { FTransform A, B; A.Blend(T[i * NL + l], T[j * NL + l], F - int32(F)); B.Blend(T[PN * NL + l], A, Walk); FTransform W = B * Gd; Links[k * NL + l]->SetWorldTransform(W); if (!l) Trunk[k] = W; if (k == 4 && l == 9) NoseLight->SetWorldLocation(W.GetLocation() + Hd(D) * 52 + FVector(0, 0, 4)); }
	}
	FVector2D P, D; Behind(1.23, P, D); World->SleighPos = P; FTransform SG = Ground(P, D, .24, .10); const double Rk = FMath::Clamp(-YawRate * Speed * 2.2, -6., 6.); const double Bp = Bump > 0 ? FMath::Sin(Bump * 25) * Bump * 8 : 0; SG = FTransform(FRotator(.5 * FMath::Sin(Clock * 5.1) * FMath::Min(Speed, 1.5) + Bp, 0, Rk)) * SG; Sleigh->SetWorldTransform(SG); Trail(P - D * .30, FVector2D(-D.Y, D.X));
	{ double F = FMath::Fmod(Clock * 12.5, 2. * (NS - 1)); if (F > NS - 1) F = 2 * (NS - 1) - F; int32 i = FMath::Min(int32(F), NS - 2); for (int32 l = 0; l < NL; ++l) { FTransform A; A.Blend(SantaTab[i * NL + l], SantaTab[(i + 1) * NL + l], F - i); SantaLinks[l]->SetWorldTransform(A * SG); if (!l) SleighLight->SetWorldLocation(SG.TransformPosition(FVector(-150, 0, 190))); } }
	for (int32 k = 0; k < Cargo.Num(); ++k) Cargo[k]->SetWorldTransform(CargoRel[k] * SG);
	auto Rope = [&](int32 i, FVector A, FVector B) { FVector V = B - A; Ropes[i]->SetWorldTransform(FTransform(FRotationMatrix::MakeFromZ(V).ToQuat(), (A + B) * .5, FVector(.013, .013, V.Size() / 100))); }; auto Pt = [](const FTransform& T, double X, double Y, double Z) { return T.TransformPosition(ASleighWorld::ToUE(X, Y, Z)); };
	for (int32 k = 0; k < 5; ++k) for (int32 q = -1; q <= 1; q += 2) { int32 Sd = k == 0 || k == 2 ? 1 : k == 1 || k == 3 ? -1 : q; FVector E = Pt(Trunk[k], -.032, q * .041, .016); FVector B = k < 2 ? Pt(SG, .437, .1 * Sd, .125 + .004 * q) : k < 4 ? Pt(Trunk[k - 2], .030, q * .041, .018) : Pt(Trunk[q > 0 ? 2 : 3], .030, -q * .041, .018); Rope(k * 2 + (q > 0), E, B); }
	for (int32 q = -1; q <= 1; q += 2) Rope(10 + (q > 0), Pt(SG, .143, q * .018, .288), Pt(Trunk[4], -.01, q * .042, .022));
	// powder thrown up by runners and feet
	PuffAcc += Dt * FMath::Clamp(Speed - .25, 0., 2.) * 190; FVector Fw = Hd(D); while (PuffAcc > 1) { PuffAcc -= 1; FPuff& U = Puffs[PuffI]; PuffI = (PuffI + 1) % PUFFS; const bool bRun = FMath::FRand() < .7f; double Y = FMath::RandBool() ? 1 : -1; if (bRun) { U.P = Pt(SG, FMath::FRandRange(-.30, .30), Y * .105, .004); U.V = Fw * Speed * 160 + SG.GetRotation().GetAxisY() * -Y * FMath::FRandRange(15., 110.) + FVector(0, 0, FMath::FRandRange(40., 190.)); } else { int32 k = FMath::RandRange(0, 4); U.P = Pt(Trunk[k], FMath::FRandRange(-.05, 0.), FMath::FRandRange(-.04, .04), -.105); U.V = Fw * -40 + FVector(FMath::FRandRange(-40., 40.), FMath::FRandRange(-40., 40.), FMath::FRandRange(60., 180.)); } U.T = 0; U.L = FMath::FRandRange(.35f, .8f); U.S = FMath::Pow(FMath::FRand(), 2.f) * .75f + .12f; }
	TArray<FTransform> X; X.Reserve(PUFFS); for (FPuff& U : Puffs) { U.T += Dt; if (U.T < U.L) { U.V.Z -= 560 * Dt; U.P += U.V * Dt; X.Add(FTransform(FQuat::Identity, U.P, FVector(U.S * (1 - .6 * U.T / U.L)))); } else X.Add(FTransform(FQuat::Identity, FVector(0, 0, -9000), FVector(.01))); } Spray->BatchUpdateInstancesTransforms(0, X, true, true, true);
	// chase camera
	const bool bTitle = State == EState::Title || State == EState::Done; double Yw = FMath::Atan2(D.Y, D.X) + (bTitle ? 2.9 + .16 * FMath::Sin(Clock * .15) : 0); FVector2D CD(FMath::Cos(Yw), FMath::Sin(Yw)); double Bk = bTitle ? 1.55 : 1.16 + .16 * Speed; FVector2D CP = (bTitle ? P + D * .62 : P) - CD * Bk, AP = P + D * (bTitle ? .62 : 1.05);
	FVector WP = ASleighWorld::ToUE(CP.X, CP.Y, World->Height(CP.X, CP.Y) + (bTitle ? .34 : .80)), WA = ASleighWorld::ToUE(AP.X, AP.Y, World->Height(AP.X, AP.Y) + (bTitle ? .17 : .07)); if (!bCam) { CamPos = WP; CamAim = WA; bCam = true; } CamPos = FMath::VInterpTo(CamPos, WP, Dt, bTitle ? 2. : 5.5); CamAim = FMath::VInterpTo(CamAim, WA, Dt, bTitle ? 2. : 8.); Cam->SetWorldLocationAndRotation(CamPos, (CamAim - CamPos).Rotation()); Cam->SetFieldOfView(FMath::FInterpTo(Cam->FieldOfView, bTitle ? 52.f : bBoost ? 88.f : 74.f, Dt, 3.f)); Snowfall->SetWorldLocation(CamPos);
}

void ASleighPawn::Tick(float DtF)
{
	Super::Tick(DtF); const double Dt = FMath::Min(DtF, .05f); Clock += Dt; StateT += Dt; RunT += DtF; NoteT -= Dt; Bump -= Dt; Fps = FMath::FInterpTo(Fps, 1.f / FMath::Max(DtF, 1e-4f), DtF, 2.f); APlayerController* PC = Cast<APlayerController>(GetController()); double St = 0, Gas = 0; bool bGo = false;
	if (PC)
	{
		auto K = [&](const FKey& X) { return PC->IsInputKeyDown(X); }; auto J = [&](const FKey& X) { return PC->WasInputKeyJustPressed(X); }; St = (K(EKeys::A) || K(EKeys::Left) ? 1 : 0) - (K(EKeys::D) || K(EKeys::Right) ? 1 : 0); double Ax = PC->GetInputAnalogKeyState(EKeys::Gamepad_LeftX); if (FMath::Abs(Ax) > .15) St = -Ax;
		Gas = (K(EKeys::W) || K(EKeys::Up) ? 1 : 0) - (K(EKeys::S) || K(EKeys::Down) ? 1 : 0); double Tr = PC->GetInputAnalogKeyState(EKeys::Gamepad_RightTriggerAxis) - PC->GetInputAnalogKeyState(EKeys::Gamepad_LeftTriggerAxis); if (FMath::Abs(Tr) > .1) Gas = Tr;
		bBoost = K(EKeys::SpaceBar) || K(EKeys::LeftShift) || K(EKeys::Gamepad_FaceButton_Bottom); bGo = J(EKeys::Enter) || J(EKeys::SpaceBar) || J(EKeys::Gamepad_FaceButton_Bottom) || J(EKeys::Gamepad_Special_Right);
		if (J(EKeys::R) || J(EKeys::Gamepad_FaceButton_Top)) { ResetRun(); State = EState::Countdown; StateT = 0; } if (J(EKeys::F1)) { DlssMode = (DlssMode + 1) % 5; ApplyGraphics(); Say(DlssName(DlssMode)); } if (J(EKeys::F2)) { bRT = !bRT; ApplyGraphics(); Say(bRT ? TEXT("Hardware ray tracing on") : TEXT("Hardware ray tracing off")); } if (J(EKeys::F3)) bStats = !bStats; if (J(EKeys::M) && Music) Music->SetPaused(!Music->bIsPaused);
		if (J(EKeys::Escape)) { if (State == EState::Title) PC->ConsoleCommand(TEXT("quit")); else { ResetRun(); State = EState::Title; StateT = 0; } }
		if (J(EKeys::Q) || J(EKeys::Gamepad_FaceButton_Left)) QuackT = 0;
	}
	if (bAuto) { int32 I; World->Nearest(Lead, I); FVector2D T = World->PathAt(I * World->Length / World->Path.Num() + .55) - Lead; int32 G = -1; double Bd = 1.0; for (int32 k = 0; k < World->Gifts.Num(); ++k) if (World->GiftOn[k]) { FVector2D V = World->Gifts[k] - Lead; double d = V.Size(); if (d < Bd && (V.X * FMath::Cos(Head) + V.Y * FMath::Sin(Head)) > .8 * d) { Bd = d; G = k; } } if (G >= 0 && Bd > .12) T = World->Gifts[G] - Lead; St = FMath::Clamp(FMath::FindDeltaAngleRadians(Head, FMath::Atan2(T.Y, T.X)) * 3, -1., 1.); Gas = 1; bBoost = Cheer > .9 || (bBoost && Cheer > .1); }
	if (State == EState::Title) { if (bGo) { State = EState::Countdown; StateT = 0; } } else if (State == EState::Countdown) { if (StateT > 3) { State = EState::Race; StateT = 0; Say(TEXT("GO!")); for (USoundBase* Q : Quacks) if (Q) UGameplayStatics::PlaySound2D(this, Q, .5f); } }
	else if (State == EState::Race)
	{
		RaceT += Dt; LapT += Dt; Drive(Dt, St, Gas); FVector2D SP, SD; Behind(1.23, SP, SD);
		for (int32 k = 0; k < World->Gifts.Num(); ++k) if (World->GiftOn[k] && (FVector2D::Distance(World->Gifts[k], Lead) < .13 || FVector2D::Distance(World->Gifts[k], SP) < .17)) { World->SetGift(k, false); ++Score; Cheer = FMath::Min(1., Cheer + .09); if (Chime) UGameplayStatics::PlaySound2D(this, Chime, .5f, .94f + .02f * (Score % 8)); }
		if (Progress >= World->Length * Lap + .55) { if (Lap >= Laps) { State = EState::Done; StateT = 0; if (Best <= 0 || RaceT < Best) Best = RaceT; } else { ++Lap; Say(FString::Printf(TEXT("Lap %d"), Lap)); LapT = 0; for (int32 k = 0; k < World->Gifts.Num(); ++k) World->SetGift(k, true); } }
		QuackT -= Dt; if (QuackT <= 0) { QuackT = FMath::FRandRange(1.6, 4.2); if (USoundBase* Q = Quacks[FMath::RandRange(0, 4)]) UGameplayStatics::PlaySound2D(this, Q, .32f, FMath::FRandRange(.92f, 1.1f)); }
	}
	else { if (Speed > .02) Drive(Dt, 0, -.1); if (bGo && StateT > 1) { ResetRun(); State = EState::Countdown; StateT = 0; } }
	Place(Dt);
	if (RunT > 8) { FrameMs.Add(DtF * 1000); }
	if (ShotI < ShotT.Num() && RunT > ShotT[ShotI]) { FScreenshotRequest::RequestScreenshot(ShotDir / FString::Printf(TEXT("shot_%02d.png"), ShotI), true, false); UE_LOG(LogTemp, Display, TEXT("SLEIGH shot %d t=%.1f state=%d lap=%d score=%d speed=%.2f progress=%.1f fps=%.0f"), ShotI, RunT, int32(State), Lap, Score, Speed, Progress, Fps); ++ShotI; }
	if (QuitT > 0 && RunT > QuitT) { QuitT = 0; FrameMs.Sort(); const int32 N = FrameMs.Num(); if (N) { double Sm = 0; for (float F : FrameMs) Sm += F; UE_LOG(LogTemp, Display, TEXT("SLEIGH perf: %d frames, average %.1f fps, 1%% slowest %.1f ms, median %.2f ms, lap %d score %d race %.1f"), N, 1000. * N / Sm, FrameMs[int32(N * .99)], FrameMs[N / 2], Lap, Score, RaceT); } GLog->Flush(); FPlatformMisc::RequestExit(!FParse::Param(FCommandLine::Get(), TEXT("softquit"))); }
}

ASleighHUD::ASleighHUD() { static ConstructorHelpers::FObjectFinder<UFont> F(TEXT("/Engine/EngineFonts/Roboto.Roboto")); Face = F.Object; }
void ASleighHUD::Put(const FString& S, float X, float Y, float Px, FLinearColor C, float Align)
{
	FSlateFontInfo F = FSlateFontInfo(Face.Get(), FMath::RoundToInt(Px * .64f), TEXT("Bold")); if (Align > 0) X -= FSlateApplication::Get().GetRenderer()->GetFontMeasureService()->Measure(S, F).X * Align; FCanvasTextItem T(FVector2D(X, Y), FText::FromString(S), F, C); T.BlendMode = SE_BLEND_Translucent; T.EnableShadow(FLinearColor(0, 0, .02f, .8f * C.A), FVector2D(Px * .05f, Px * .05f)); Canvas->DrawItem(T);
}
void ASleighHUD::DrawHUD()
{
	Super::DrawHUD(); ASleighPawn* P = Cast<ASleighPawn>(GetOwningPawn()); if (!P || !Canvas) return; const float W = Canvas->ClipX, H = Canvas->ClipY, U = H / 1080; const FLinearColor Wh(1, .98, .94), Gd(1, .76, .32), Rd(.95, .12, .10); auto Tm = [](double T) { return FString::Printf(TEXT("%d:%04.1f"), int32(T / 60), FMath::Fmod(T, 60.)); }; using ES = ASleighPawn::EState;
	if (P->State == ES::Title) { Put(TEXT("MICRODUCK SLEIGH RUN"), W / 2, 110 * U, 92 * U, Gd, .5f); Put(TEXT("Three laps. Catch the presents, keep the ducks on the snow."), W / 2, 225 * U, 34 * U, Wh, .5f); Put(TEXT("Enter or A to start"), W / 2, H - 190 * U, 46 * U, Wh, .5f); Put(TEXT("W or right trigger: go     A D or stick: steer     Space: cheer boost     Q: quack     R: restart     Esc: quit"), W / 2, H - 115 * U, 26 * U, Wh, .5f); Put(FString::Printf(TEXT("F1: %s     F2: ray tracing %s     F3: frame rate     M: music"), ASleighPawn::DlssName(P->DlssMode), P->bRT ? TEXT("on") : TEXT("off")), W / 2, H - 72 * U, 24 * U, FLinearColor(.75, .85, 1), .5f); }
	else if (P->State == ES::Done) { Put(TEXT("HAPPY HOLIDAYS!"), W / 2, 130 * U, 96 * U, Gd, .5f); Put(FString::Printf(TEXT("%s     %d of %d presents     best %s"), *Tm(P->RaceT), P->Score, 40 * P->Laps, *Tm(P->Best)), W / 2, 255 * U, 46 * U, Wh, .5f); Put(TEXT("Enter to go again     Esc for the title"), W / 2, H - 130 * U, 34 * U, Wh, .5f); }
	else
	{
		DrawRect(FLinearColor(0, .01f, .04f, .5f), 36 * U, 34 * U, 260 * U, 140 * U); DrawRect(FLinearColor(0, .01f, .04f, .5f), W - 420 * U, 34 * U, 384 * U, 92 * U); Put(Tm(P->RaceT), 60 * U, 46 * U, 64 * U, Wh); Put(FString::Printf(TEXT("Lap %d / %d"), P->Lap, P->Laps), 60 * U, 120 * U, 36 * U, Gd); Put(FString::Printf(TEXT("%d presents"), P->Score), W - 60 * U, 46 * U, 56 * U, Gd, 1); const float BW = 420 * U, BX = W / 2 - BW / 2, BY = H - 74 * U; DrawRect(FLinearColor(0, 0, 0, .45f), BX - 4 * U, BY - 4 * U, BW + 8 * U, 26 * U); DrawRect(P->bBoost ? Gd : Rd, BX, BY, BW * P->Cheer, 18 * U); Put(TEXT("CHEER"), W / 2, BY - 34 * U, 24 * U, Wh, .5f);
		if (P->State == ES::Countdown) Put(FString::FromInt(FMath::Clamp(3 - int32(P->StateT), 1, 3)), W / 2, H * .28f, 190 * U, Gd, .5f);
	}
	if (P->NoteT > 0) Put(P->Note, W / 2, H * .30f, 74 * U, FLinearColor(1, .9, .6, FMath::Min(1., P->NoteT * 2)), .5f); if (P->bStats) Put(FString::Printf(TEXT("%.0f fps   %s   ray tracing %s"), P->Fps, ASleighPawn::DlssName(P->DlssMode), P->bRT ? TEXT("on") : TEXT("off")), W - 30 * U, H - 44 * U, 24 * U, Wh, 1);
}

ASleighGameMode::ASleighGameMode() { DefaultPawnClass = ASleighPawn::StaticClass(); HUDClass = ASleighHUD::StaticClass(); }
void ASleighGameMode::InitGame(const FString& M, const FString& O, FString& E) { Super::InitGame(M, O, E); GetWorld()->SpawnActor<ASleighWorld>(); }
