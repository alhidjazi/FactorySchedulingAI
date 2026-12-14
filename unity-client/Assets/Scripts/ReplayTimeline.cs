using System;
using System.Collections.Generic;
using System.Linq;

namespace FactoryReplay
{
    [Serializable]
    public sealed class ReplayRecording
    {
        public int schema_version, seed, setup_count;
        public string scheduler, scenario_id, condition, outage_activity;
        public double duration, makespan, total_tardiness, machine_setup_time, processing_time_uncertainty;
        public string[] machines;
        public RecordedJob[] jobs;
        public RecordedEvent[] events;
    }

    [Serializable]
    public sealed class RecordedJob
    {
        public string job_id, family;
        public double release_time, due_date;
        public int operation_count;
    }

    [Serializable]
    public sealed class RecordedEvent
    {
        public string @event, machine_id, job_id, operation_id;
        public double time;
    }

    public enum MachineMode { Idle, Processing, Setup, Down }

    public sealed class MachineFrame
    {
        public MachineMode Mode, SuspendedMode;
        public string Job = "", Operation = "";
    }

    public sealed class JobFrame
    {
        public int Completed;
        public string Machine = "";
    }

    public readonly struct MachineSpan
    {
        public readonly string Machine, Job;
        public readonly MachineMode Mode;
        public readonly double Start, End;

        public MachineSpan(string machine, string job, MachineMode mode, double start, double end)
        {
            Machine = machine;
            Job = job;
            Mode = mode;
            Start = start;
            End = end;
        }
    }

    public sealed class ReplayTimeline
    {
        public readonly ReplayRecording Recording;
        public readonly Dictionary<string, MachineFrame> Machines = new();
        public readonly Dictionary<string, JobFrame> Jobs = new();
        public readonly List<MachineSpan> Spans = new();
        public readonly double[] Markers;
        public int EventIndex { get; private set; }
        public double Time { get; private set; }

        public ReplayTimeline(ReplayRecording recording)
        {
            if (recording == null || recording.schema_version != 1 ||
                recording.machines == null || recording.machines.Length != 3 ||
                recording.jobs == null || recording.jobs.Length != 10 ||
                recording.events == null || recording.events.Length == 0 ||
                double.IsNaN(recording.duration) || double.IsInfinity(recording.duration) ||
                recording.duration <= 0)
                throw new ArgumentException("Geçerli bir v1 10×3 simülasyon kaydı gerekli.");

            Recording = recording;
            foreach (string id in recording.machines) Machines.Add(id, new MachineFrame());
            foreach (RecordedJob job in recording.jobs) Jobs.Add(job.job_id, new JobFrame());

            var lastChange = recording.machines.ToDictionary(id => id, _ => 0.0);
            double previous = 0;
            foreach (RecordedEvent item in recording.events)
            {
                if (double.IsNaN(item.time) || item.time < previous || item.time > recording.duration)
                    throw new ArgumentException("Olay zamanları sıralı ve kayıt aralığında olmalı.");
                previous = item.time;
                MachineFrame machine = Machines[item.machine_id];
                MachineMode before = machine.Mode;
                string previousJob = machine.Job;
                Apply(item);
                if (machine.Mode == before && machine.Job == previousJob) continue;
                AddSpan(item.machine_id, previousJob, before, lastChange[item.machine_id], item.time);
                lastChange[item.machine_id] = item.time;
            }

            foreach (string id in recording.machines)
                AddSpan(id, Machines[id].Job, Machines[id].Mode, lastChange[id], recording.duration);

            Markers = recording.events.Select(item => item.time)
                .Concat(recording.jobs.Select(job => job.release_time))
                .Append(0.0).Append(recording.duration).Distinct().OrderBy(time => time).ToArray();
            Seek(0);
        }

        private void AddSpan(string machine, string job, MachineMode mode, double start, double end)
        {
            if (mode != MachineMode.Idle && end > start)
                Spans.Add(new MachineSpan(machine, job, mode, start, end));
        }

        public void Seek(double time)
        {
            Time = Math.Clamp(time, 0, Recording.duration);
            EventIndex = 0;
            foreach (MachineFrame machine in Machines.Values)
            {
                machine.Mode = machine.SuspendedMode = MachineMode.Idle;
                machine.Job = machine.Operation = "";
            }
            foreach (JobFrame job in Jobs.Values)
            {
                job.Completed = 0;
                job.Machine = "";
            }
            ApplyThroughTime();
        }

        public void Advance(double delta)
        {
            Time = Math.Clamp(Time + delta, 0, Recording.duration);
            ApplyThroughTime();
        }

        private void ApplyThroughTime()
        {
            while (EventIndex < Recording.events.Length && Recording.events[EventIndex].time <= Time)
                Apply(Recording.events[EventIndex++]);
        }

        private void Apply(RecordedEvent item)
        {
            MachineFrame machine = Machines[item.machine_id];
            switch (item.@event)
            {
                case "setup_started":
                case "operation_started":
                    machine.Mode = item.@event == "setup_started" ? MachineMode.Setup : MachineMode.Processing;
                    machine.Job = item.job_id;
                    machine.Operation = item.operation_id;
                    Jobs[item.job_id].Machine = item.machine_id;
                    break;
                case "setup_completed":
                    machine.Mode = MachineMode.Idle;
                    break;
                case "operation_completed":
                    JobFrame job = Jobs[item.job_id];
                    job.Completed++;
                    job.Machine = "";
                    machine.Mode = MachineMode.Idle;
                    machine.Job = machine.Operation = "";
                    break;
                case "machine_breakdown":
                    machine.SuspendedMode = machine.Mode;
                    machine.Mode = MachineMode.Down;
                    break;
                case "repair_started":
                    break;
                case "repair_completed":
                    machine.Mode = machine.SuspendedMode;
                    break;
                default:
                    throw new ArgumentException("Bilinmeyen simülasyon olayı: " + item.@event);
            }
        }
    }
}
