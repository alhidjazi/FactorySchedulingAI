using System.IO;
using FactorySchedulingAI.Live;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class FactoryLiveSceneBuilder
{
    private const string ScenePath = "Assets/Scenes/FactoryLive.unity";

    [MenuItem("FactorySchedulingAI/Create or Open Live Factory Scene")]
    public static void CreateOrOpen()
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
            return;

        if (File.Exists(ScenePath))
        {
            EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);
            return;
        }

        Directory.CreateDirectory("Assets/Scenes");
        Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var root = new GameObject("Factory Live Simulation");
        var view = root.AddComponent<LiveFactoryView>();
        var controller = root.AddComponent<LiveSimulationController>();
        var dashboard = root.AddComponent<LiveSimulationDashboard>();
        controller.factoryView = view;
        dashboard.controller = controller;

        EditorSceneManager.MarkSceneDirty(scene);
        if (!EditorSceneManager.SaveScene(scene, ScenePath))
        {
            Debug.LogError("Could not save " + ScenePath);
            return;
        }
        Selection.activeGameObject = root;
        AssetDatabase.Refresh();
        Debug.Log("Live factory scene created. Enter Play Mode and connect to the Python bridge.");
    }
    [MenuItem("FactorySchedulingAI/Validate Live Message Models")]
    public static void ValidateModels()
    {
        var connected = BridgeJson.Parse(
            "{\"type\":\"connected\",\"protocol_version\":\"1.0\",\"request_id\":null," +
            "\"payload\":{\"run_id\":null,\"status\":\"idle\",\"configuration\":null,\"metrics\":null}}");
        var decision = BridgeJson.Parse(
            "{\"type\":\"agent_decision\",\"protocol_version\":\"1.0\"," +
            "\"payload\":{\"scheduler\":\"SPT\",\"job_id\":\"J1\",\"machine_id\":\"M1\"," +
            "\"action_index\":null,\"action_mask\":null,\"reward\":null}}");
        var machine = BridgeJson.Parse(
            "{\"type\":\"machine_event\",\"protocol_version\":\"1.0\"," +
            "\"payload\":{\"event\":\"operation_started\",\"machine_id\":\"M1\"}}");
        string configuration = BridgeJson.Configure("SPT", "protocol_seed42_50k",
            42, 10, 3, 20f, 0.2f, true, true);
        var parsed = JsonUtility.FromJson<BridgeConfiguration>(configuration);

        if (connected.payload.status != "idle" || decision.payload.scheduler != "SPT" ||
            decision.payload.job_id != "J1" || machine.payload.@event != "operation_started" ||
            parsed.scenario.job_count != 10 || parsed.scenario.machine_count != 3 ||
            parsed.simulation_speed != 20f || configuration.Contains("NaN"))
            throw new System.InvalidOperationException("Live message validation failed.");

        Debug.Log("Live message models validated successfully.");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new System.InvalidOperationException(message);
    }

    [MenuItem("FactorySchedulingAI/Validate Live Analytics")]
    public static void ValidateAnalytics()
    {
        var analytics = new LiveRunAnalytics();
        analytics.ClearTrace(3);
        foreach (var item in new[] {
            new BridgePayload { machine_id = "M1", job_id = "J1", @event = "setup_started", time = 1 },
            new BridgePayload { machine_id = "M1", @event = "machine_breakdown", time = 2 },
            new BridgePayload { machine_id = "M1", @event = "repair_started", time = 2 },
            new BridgePayload { machine_id = "M1", @event = "repair_completed", time = 5 },
            new BridgePayload { machine_id = "M1", @event = "setup_completed", time = 7 },
            new BridgePayload { machine_id = "M1", job_id = "J1", @event = "operation_started", time = 7 },
            new BridgePayload { machine_id = "M1", @event = "operation_completed", time = 10 },
        }) analytics.Record(item);
        var spans = analytics.Tracks["M1"].Spans;
        Require(spans.Count == 4, "Expected four timeline spans");
        Require(spans[0].Mode == "SETUP" && spans[0].Start == 1 && spans[0].End == 2, "Setup before outage");
        Require(spans[1].Mode == "DOWN" && spans[1].Start == 2 && spans[1].End == 5, "Outage interval");
        Require(spans[2].Mode == "SETUP" && spans[2].Start == 5 && spans[2].End == 7, "Resumed setup");
        Require(spans[3].Mode == "BUSY" && spans[3].Start == 7 && spans[3].End == 10, "Processing interval");

        var standard = JsonUtility.FromJson<BridgeConfiguration>(
            BridgeJson.Configure("SPT", "protocol_seed42_50k", 42, 10, 3, 1f, 0f, false, false));
        var combined = JsonUtility.FromJson<BridgeConfiguration>(
            BridgeJson.Configure("PPO", "protocol_seed42_50k", 42, 10, 3, 1f, 0.2f, true, true));
        Require(!standard.scenario.HasBreakdown && !standard.scenario.HasSetup, "Standard flags");
        Require(combined.scenario.HasBreakdown && combined.scenario.HasSetup, "Combined flags");
        Require(standard.scenario.ComparisonKey() != combined.scenario.ComparisonKey(), "Different scenarios");

        var result = new BridgePayload {
            run_id = "unit-standard", status = "completed", configuration = standard,
            metrics = new BridgeMetrics { makespan = 10f }, decision_count = 1,
        };
        analytics.Finish(result, 2);
        analytics.Finish(result, 2);
        analytics.Finish(new BridgePayload {
            run_id = "unit-combined", status = "completed", configuration = combined,
            metrics = new BridgeMetrics { makespan = 15f }, decision_count = 1,
        }, 7);
        Require(analytics.ResultCount == 2, "Duplicate completion excluded");
        analytics.ClearTrace(3);
        Require(analytics.Tracks["M1"].Spans.Count == 0, "Trace reset");
        Require(analytics.Compare(standard).Length == 1 &&
            analytics.Compare(combined).Length == 1, "Only matching scenarios compared");
        Debug.Log("Live analytics validated: interruption/resume, reset, scenario matching and completion history.");
    }

    [MenuItem("FactorySchedulingAI/Build Live Linux Player")]
    public static void BuildLinux()
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        string directory = EditorUtility.SaveFolderPanel("Choose Linux build directory", "", "FactoryLive");
        if (string.IsNullOrEmpty(directory)) return;
        BuildLinuxAt(Path.Combine(directory, "FactorySchedulingAI.x86_64"));
    }

    public static void BuildLinuxBatch()
    {
        string[] args = System.Environment.GetCommandLineArgs();
        int index = System.Array.IndexOf(args, "-live-build-path");
        if (index < 0 || index + 1 >= args.Length)
            throw new System.ArgumentException("-live-build-path is required.");
        BuildLinuxAt(args[index + 1]);
    }

    private static void BuildLinuxAt(string output)
    {
        if (!File.Exists(ScenePath))
            throw new System.InvalidOperationException("Create and save FactoryLive.unity before building.");
        if (!BuildPipeline.IsBuildTargetSupported(BuildTargetGroup.Standalone, BuildTarget.StandaloneLinux64))
            throw new System.InvalidOperationException("Install Linux Build Support in Unity Hub for this Editor.");
        string fullPath = Path.GetFullPath(output);
        Directory.CreateDirectory(Path.GetDirectoryName(fullPath));
        BuildReport report = BuildPipeline.BuildPlayer(new BuildPlayerOptions {
            scenes = new[] { ScenePath },
            locationPathName = fullPath,
            target = BuildTarget.StandaloneLinux64,
            options = BuildOptions.StrictMode,
        });
        if (report.summary.result != BuildResult.Succeeded)
            throw new System.InvalidOperationException("Live Linux player build failed: " + report.summary.result);
        Debug.Log("Live Linux player built at " + fullPath);
    }
}
