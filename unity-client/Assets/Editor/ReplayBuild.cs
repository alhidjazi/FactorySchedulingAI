using System;
using System.IO;
using System.Linq;
using FactoryReplay;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class ReplayBuild
{
    public static void BuildLinux()
    {
        var sample = Resources.Load<TextAsset>("CombinedReplay");
        var timeline = new ReplayTimeline(JsonUtility.FromJson<ReplayRecording>(sample.text));
        RecordedEvent outage = timeline.Recording.events.First(item => item.@event == "machine_breakdown");
        RecordedEvent repair = timeline.Recording.events.First(item => item.@event == "repair_completed");
        timeline.Seek(outage.time);
        Require(timeline.Machines[outage.machine_id].Mode == MachineMode.Down, "Outage state");
        Require(timeline.Machines[outage.machine_id].SuspendedMode == MachineMode.Setup, "Interrupted setup");
        timeline.Seek(repair.time);
        Require(timeline.Machines[outage.machine_id].Mode == MachineMode.Setup, "Setup resumed after repair");
        timeline.Seek(timeline.Recording.duration);
        Require(timeline.Recording.jobs.All(job => timeline.Jobs[job.job_id].Completed == job.operation_count), "All jobs completed");
        Require(timeline.Spans.Count(span => span.Mode == MachineMode.Down) == 1, "Single outage");
        Require(Math.Abs(timeline.Spans.Where(span => span.Mode == MachineMode.Setup).Sum(span => span.End - span.Start)
            - timeline.Recording.machine_setup_time) < 1e-8, "Setup spans match recorded work");
        timeline.Seek(0);
        Require(timeline.Jobs.Values.All(job => job.Completed == 0), "Rewind resets jobs");
        Debug.Log($"Replay verification passed: {timeline.Recording.events.Length} events, outage and repair, setup totals, 10 jobs, rewind.");

        const string scenePath = "Assets/Scenes/FactoryReplay.unity";
        if (!File.Exists(scenePath))
        {
            Directory.CreateDirectory("Assets/Scenes");
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene);
            EditorSceneManager.SaveScene(scene, scenePath);
        }
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(scenePath, true) };
        PlayerSettings.productName = "Factory Replay";
        PlayerSettings.companyName = "FactorySchedulingAI";
        PlayerSettings.defaultScreenWidth = 1440;
        PlayerSettings.defaultScreenHeight = 900;
        PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
        string buildPath = ReadOption("-replay-build-path");
        if (string.IsNullOrWhiteSpace(buildPath))
            throw new ArgumentException("-replay-build-path is required");
        Directory.CreateDirectory(Path.GetDirectoryName(buildPath));
        var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
        {
            scenes = new[] { scenePath },
            locationPathName = buildPath,
            target = BuildTarget.StandaloneLinux64,
            options = BuildOptions.StrictMode,
        });
        if (report.summary.result != BuildResult.Succeeded)
            throw new InvalidOperationException("Replay player build failed: " + report.summary.result);
    }

    private static string ReadOption(string option)
    {
        string[] args = Environment.GetCommandLineArgs();
        int index = Array.IndexOf(args, option);
        return index >= 0 && index + 1 < args.Length ? args[index + 1] : null;
    }

    private static void Require(bool condition, string name)
    {
        if (!condition) throw new InvalidOperationException("Replay verification failed: " + name);
    }
}
