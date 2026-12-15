----------------------- MODULE PamConfiguration -----------------------
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS PublishComplete, IsolatedClient, PinGeneration

Generations == 1..2
Requests == 1..2
Handles == 0..2

VARIABLES generation, published, pinned, phase, owner, result

vars == <<generation, published, pinned, phase, owner, result>>

Policy(g, r) == g = 1 /\ r = 1
Handle(r) == IF IsolatedClient THEN r ELSE 0

Init ==
    /\ generation = [g \in Generations |-> "absent"]
    /\ published = 0
    /\ pinned = [r \in Requests |-> 0]
    /\ phase = [r \in Requests |-> "idle"]
    /\ owner = [h \in Handles |-> 0]
    /\ result = [r \in Requests |-> "pending"]

Stage(g) ==
    /\ generation[g] = "absent"
    /\ generation' = [generation EXCEPT ![g] = "copying"]
    /\ UNCHANGED <<published, pinned, phase, owner, result>>

Complete(g) ==
    /\ generation[g] = "copying"
    /\ generation' = [generation EXCEPT ![g] = "ready"]
    /\ UNCHANGED <<published, pinned, phase, owner, result>>

Publish(g) ==
    /\ generation[g] \in IF PublishComplete THEN {"ready"} ELSE {"copying", "ready"}
    /\ published' = g
    /\ UNCHANGED <<generation, pinned, phase, owner, result>>

Crash(g) ==
    /\ generation[g] = "copying"
    /\ published # g
    /\ generation' = [generation EXCEPT ![g] = "absent"]
    /\ UNCHANGED <<published, pinned, phase, owner, result>>

Begin(r) ==
    /\ phase[r] = "idle"
    /\ published # 0
    /\ pinned' = [pinned EXCEPT ![r] = published]
    /\ phase' = [phase EXCEPT ![r] = "checking"]
    /\ owner' = [owner EXCEPT ![Handle(r)] = r]
    /\ UNCHANGED <<generation, published, result>>

Check(r) ==
    /\ phase[r] = "checking"
    /\ LET g == IF PinGeneration THEN pinned[r] ELSE published
       IN result' = [result EXCEPT ![r] = IF Policy(g, owner[Handle(r)]) THEN "allow" ELSE "deny"]
    /\ phase' = [phase EXCEPT ![r] = "finished"]
    /\ UNCHANGED <<generation, published, pinned, owner>>

Next ==
    \/ \E g \in Generations : Stage(g) \/ Complete(g) \/ Publish(g) \/ Crash(g)
    \/ \E r \in Requests : Begin(r) \/ Check(r)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ generation \in [Generations -> {"absent", "copying", "ready"}]
    /\ published \in Generations \cup {0}
    /\ pinned \in [Requests -> Generations \cup {0}]
    /\ phase \in [Requests -> {"idle", "checking", "finished"}]
    /\ owner \in [Handles -> Requests \cup {0}]
    /\ result \in [Requests -> {"pending", "allow", "deny"}]

PublishedReady == published = 0 \/ generation[published] = "ready"
PinnedReady == \A r \in Requests : pinned[r] = 0 \/ generation[pinned[r]] = "ready"
NoCrossRequestGrant == \A r \in Requests : result[r] = "allow" => Policy(pinned[r], r)

=======================================================================
