#pragma once
#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "GameFramework/Pawn.h"
#include "GameFramework/HUD.h"
#include "SleighGame.generated.h"

class UStaticMeshComponent; class UInstancedStaticMeshComponent; class UProceduralMeshComponent; class UCameraComponent; class UAudioComponent; class UPointLightComponent; class USoundBase; class UStaticMesh;

/** Track, terrain heights and every piece of scenery, built at run time from Content/Data. Scene metres, right handed; ToUE converts. */
UCLASS()
class ASleighWorld : public AActor
{
	GENERATED_BODY()
public:
	ASleighWorld();
	virtual void BeginPlay() override;
	virtual void Tick(float Dt) override;
	double Height(double X, double Y) const;
	/** Nearest track sample; returns distance from the centre line, signed + on the left. */
	double Nearest(const FVector2D& P, int32& Index) const;
	FVector2D PathAt(double S) const;
	FVector2D PathDir(int32 I) const;
	static FVector ToUE(double X, double Y, double Z) { return FVector(X * 400., -Y * 400., Z * 400.); }
	static UStaticMesh* Mesh(const FString& Name);
	UStaticMeshComponent* Add(const FString& MeshName, const FTransform& T, bool bMovable);
	void SetGift(int32 I, bool bOn);

	TArray<FVector2D> Path; TArray<FVector2D> Gifts; TArray<bool> GiftOn;
	double Length = 0, Half = .6;
	FVector2D SleighPos = FVector2D::ZeroVector;
private:
	UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> GiftMesh;
	UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> TrainCars;
	UPROPERTY() TArray<TObjectPtr<UPointLightComponent>> Lights;
	struct FAnim { int32 Kind = 0; FTransform Base; TArray<UStaticMeshComponent*> Parts; double Phase = 0, Yaw = 0; FVector2D P = FVector2D::ZeroVector; };
	TArray<FAnim> Anims; TArray<FVector> Rail; TArray<double> RailS; TArray<float> LightBase; TArray<float> Heights; int32 HN = 0; double HE = 0; double Clock = 0;
	FTransform RailAt(double S) const;
};

UCLASS()
class ASleighPawn : public APawn
{
	GENERATED_BODY()
public:
	ASleighPawn();
	virtual void BeginPlay() override;
	virtual void Tick(float Dt) override;
	enum class EState : uint8 { Title, Countdown, Race, Done };
	EState State = EState::Title; double StateT = 0, RaceT = 0, Best = 0, LapT = 0; int32 Lap = 1, Laps = 3, Score = 0; double Cheer = 0; double Speed = 0; bool bBoost = false; int32 DlssMode = 0; bool bRT = true; bool bStats = false; float Fps = 0; bool bPaused = false; FString Note; double NoteT = 0;
	static const TCHAR* DlssName(int32 M);
private:
	void ResetRun(); void Drive(double Dt, double Steer, double Gas); void Place(double Dt); void ApplyGraphics(); void Trail(const FVector2D& P, const FVector2D& N); void Say(const FString& S) { Note = S; NoteT = 2.2; }
	/** Pose on the recorded trail, Back scene metres behind the lead duck. */
	void Behind(double Back, FVector2D& P, FVector2D& D) const;
	FTransform Ground(const FVector2D& P, const FVector2D& D, double L, double W) const;
	UPROPERTY() TObjectPtr<ASleighWorld> World;
	UPROPERTY() TObjectPtr<UCameraComponent> Cam;
	UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> Links;
	UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> SantaLinks;
	UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> Cargo;
	UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> Ropes;
	UPROPERTY() TObjectPtr<UStaticMeshComponent> Sleigh;
	UPROPERTY() TObjectPtr<UStaticMeshComponent> Snowfall;
	UPROPERTY() TObjectPtr<UStaticMesh> RopeMesh;
	UPROPERTY() TObjectPtr<UInstancedStaticMeshComponent> Spray;
	UPROPERTY() TObjectPtr<UProceduralMeshComponent> Ruts;
	UPROPERTY() TObjectPtr<UPointLightComponent> NoseLight;
	UPROPERTY() TObjectPtr<UPointLightComponent> SleighLight;
	UPROPERTY() TObjectPtr<UAudioComponent> Music;
	UPROPERTY() TArray<TObjectPtr<USoundBase>> Quacks;
	UPROPERTY() TObjectPtr<USoundBase> Chime;
	UPROPERTY() TObjectPtr<USoundBase> Whoosh;
	TArray<FTransform> DuckTab, SantaTab, CargoRel; TArray<FVector2D> Hist; FVector2D Lead = FVector2D::ZeroVector; double Head = 0; double Phase = 0, Clock = 0, Progress = 0, LastS = 0, Bump = 0, QuackT = 2; int32 LastIdx = 0; double YawRate = 0;
	FVector CamPos = FVector::ZeroVector, CamAim = FVector::ZeroVector; bool bCam = false;
	struct FPuff { FVector P, V; float T = 9, L = 1, S = 1; }; TArray<FPuff> Puffs; int32 PuffI = 0; double PuffAcc = 0;
	TArray<FVector> RV, RN; TArray<FVector2D> RU; int32 RutI = 0; FVector2D RutLast = FVector2D::ZeroVector;
	bool bAuto = false; TArray<double> ShotT; int32 ShotI = 0; FString ShotDir; double RunT = 0, QuitT = 0; double FpsSum = 0; int32 FpsN = 0; TArray<float> FrameMs;
};

UCLASS()
class ASleighHUD : public AHUD
{
	GENERATED_BODY()
public:
	ASleighHUD();
	UPROPERTY() TObjectPtr<class UFont> Face;
public:
	virtual void DrawHUD() override;
private:
	void Put(const FString& S, float X, float Y, float Px, FLinearColor C, float Align = 0);
};

UCLASS()
class ASleighGameMode : public AGameModeBase
{
	GENERATED_BODY()
public:
	ASleighGameMode();
	virtual void InitGame(const FString& MapName, const FString& Options, FString& Error) override;
};
