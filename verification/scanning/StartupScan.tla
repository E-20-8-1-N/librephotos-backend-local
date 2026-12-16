----------------------------- MODULE StartupScan -----------------------------
(* Startup ingestion while every regular worker stays in unrelated work,     *)
(* CPU stays busy and recognition models never arrive. One reserved worker    *)
(* runs the folder check, scan head and file work. Detailed scan exclusivity,  *)
(* retries and counts are covered by LibraryWatch, QueueLease and JobRetry.     *)
(* Design "shared" leaves the check in the shared queue; "headOnly" leaves    *)
(* the file work there; "prerequisite" waits for models; "idle" waits for CPU.*)
(* "stale" does not route a check saved before this process started.          *)
EXTENDS Naturals, FiniteSets
CONSTANTS Design, MaxCrashes
Tasks == {"check", "scan", "read"}
States == {"none", "waiting", "queued", "running", "done"}
VARIABLES task, worker, crashes, shown, oldCheck, routesReady
startup == <<oldCheck, routesReady>>
vars == <<task, worker, crashes, shown, startup>>

TypeOK == /\ task \in [Tasks -> States]
          /\ worker \in Tasks \cup {"absent", "idle"}
          /\ crashes \in 0..MaxCrashes /\ shown \in BOOLEAN
          /\ oldCheck \in BOOLEAN /\ routesReady \in BOOLEAN

Init == /\ oldCheck \in BOOLEAN /\ routesReady = FALSE
        /\ task = [t \in Tasks |-> IF oldCheck /\ t = "check"
                                  THEN "queued" ELSE "none"]
        /\ worker = "absent" /\ crashes = 0 /\ shown = FALSE

Routed(t) == /\ Design # "shared"
             /\ (t # "read" \/ Design # "headOnly")
             /\ ~(Design = "stale" /\ oldCheck /\ t = "check")

(* Pool.run -> store.route_waiting_tasks normalizes pending routes before     *)
(* the pool starts the folder watch and workers.                              *)
Route == /\ ~routesReady /\ routesReady' = TRUE
         /\ UNCHANGED <<task, worker, crashes, shown, oldCheck>>

(* FolderWatch._look_when_due, then _hand_over -> request_check, after the    *)
(* startup settling interval. Regular periodic looks still wait for idle CPU.*)
Look == /\ routesReady /\ task["check"] = "none" /\ Design # "idle"
        /\ task' = [task EXCEPT !["check"] = "queued"]
        /\ UNCHANGED <<worker, crashes, shown, startup>>

(* Pool.start_scan_worker -> start_worker with scan-only WorkerSettings and   *)
(* limits independent of the adjustable background width.                    *)
StartWorker == /\ routesReady /\ worker = "absent"
               /\ \E t \in Tasks : task[t] = "queued" /\ Routed(t)
               /\ worker' = "idle"
               /\ UNCHANGED <<task, crashes, shown, startup>>

(* Worker.run_one -> store.claim, restricted to SCAN_QUEUE.                   *)
Claim(t) == /\ worker = "idle" /\ task[t] = "queued" /\ Routed(t)
            /\ task' = [task EXCEPT ![t] = "running"] /\ worker' = t
            /\ UNCHANGED <<crashes, shown, startup>>

(* library_check._start_scan commits the runnable scan, with no model         *)
(* prerequisite; the check's task then succeeds. No conflicting scan or path  *)
(* mutation is present in this capacity model.                                *)
Compare == /\ worker = "check"
           /\ task' = [task EXCEPT !["check"] = "done",
                         !["scan"] = IF Design = "prerequisite"
                                     THEN "waiting" ELSE "queued"]
           /\ worker' = "idle" /\ UNCHANGED <<crashes, shown, startup>>

(* scan_jobs._queue_scan_work -> enqueue_pieces -> store._stage_pieces uses   *)
(* the same routes as store._row, so every file group is in SCAN_QUEUE too.    *)
Scan == /\ worker = "scan"
        /\ task' = [task EXCEPT !["scan"] = "done", !["read"] = "queued"]
        /\ worker' = "idle" /\ UNCHANGED <<crashes, shown, startup>>

(* file_handlers.handle_file_group: metadata and thumbnails make the photo    *)
(* visible without running recognition.                                       *)
Read == /\ worker = "read"
        /\ task' = [task EXCEPT !["read"] = "done"]
        /\ worker' = "idle" /\ shown' = TRUE /\ UNCHANGED <<crashes, startup>>

(* Pool.replace/requeue_worker or requeue_expired makes the lost task ready;  *)
(* the bounded crash abstracts the lease and restart delay.                   *)
Crash == /\ worker \in Tasks /\ crashes < MaxCrashes
         /\ task' = [task EXCEPT ![worker] = "queued"]
         /\ worker' = "absent" /\ crashes' = crashes + 1
         /\ UNCHANGED <<shown, startup>>

IdleExit == /\ worker = "idle"
            /\ ~\E t \in Tasks : task[t] = "queued" /\ Routed(t)
            /\ worker' = "absent" /\ UNCHANGED <<task, crashes, shown, startup>>

Next == \/ Route \/ Look \/ StartWorker \/ Compare \/ Scan \/ Read \/ Crash \/ IdleExit
        \/ \E t \in Tasks : Claim(t)
Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(Route) /\ WF_vars(Look) /\ WF_vars(StartWorker)
        /\ \A t \in Tasks : WF_vars(Claim(t))
        /\ WF_vars(Compare) /\ WF_vars(Scan) /\ WF_vars(Read)

WorkerOwnsTask == {t \in Tasks : task[t] = "running"}
                  = IF worker \in Tasks THEN {worker} ELSE {}
ReadAfterScan == task["read"] # "none" => task["scan"] = "done"
VisibleAfterRead == shown => task["read"] = "done"
PhotosShown == <>shown
=============================================================================
