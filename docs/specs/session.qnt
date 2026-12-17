module session {
  type State = {
    phase: str, cached: bool, borrowed: bool, owned: int, inFlight: bool,
    output: List[int], cursor: int, grammar: int, draft: int, last: str
  }
  var s: State
  var pending: bool

  pure val empty: State = {
    phase: "idle", cached: false, borrowed: false, owned: 0, inFlight: false,
    output: [], cursor: 0, grammar: 0, draft: -1, last: "init"
  }
  pure val reference = [1, 0, 1]
  pure def cost(x: State): int = x.owned + (if (x.cached) 1 else 0)
  action init = all { s' = empty, pending' = false }

  action start(hit: bool): bool = all {
    pending' = pending,
    s.phase == "idle",
    not(hit) or s.cached,
    val need = if (hit) 1 else 2
    all {
      cost(s) + need <= 2,
      s' = { ...empty, phase: "ready", cached: s.cached, borrowed: hit, owned: need,
             last: if (hit) "hit" else "cold" }
    }
  }
  action submit(token: int): bool = all {
    pending' = true,
    s.phase == "ready",
    s.cursor < reference.length(),
    s' = { ...s, phase: "checking", inFlight: true, cursor: s.cursor + 1,
           grammar: s.grammar + 1, draft: token, last: "submit" }
  }
  action complete = all {
    pending' = false,
    s.phase == "checking",
    val truth = reference[s.output.length()]
    val accept = s.draft == truth
    s' = { ...s, phase: "ready", inFlight: false, draft: -1,
           output: s.output.append(if (accept) s.draft else truth),
           cursor: if (accept) s.cursor else s.output.length() + 1,
           grammar: if (accept) s.grammar else s.output.length() + 1,
           last: if (accept) "accept" else "replace" }
  }
  action cancel = all {
    pending' = pending,
    s.phase == "checking" or s.phase == "ready",
    s' = { ...s, phase: "draining", last: "cancel" }
  }
  action fence = all {
    pending' = false,
    s.phase == "draining", s.inFlight,
    s' = { ...s, cursor: s.output.length(), grammar: s.output.length(),
           inFlight: false, draft: -1, last: "fence" }
  }
  action release = all {
    pending' = pending,
    s.phase == "draining", not(s.inFlight),
    s' = { ...empty, cached: s.cached, last: "release" }
  }
  action finish = all {
    pending' = pending,
    s.phase == "ready", s.cursor == reference.length(),
    s' = { ...empty, cached: true, last: "finish" }
  }
  action evict = all {
    pending' = pending,
    s.cached, not(s.borrowed),
    s' = { ...s, cached: false, last: "evict" }
  }
  action step = any {
    start(false), start(true), submit(0), submit(1),
    complete, cancel, fence, release, finish, evict
  }

  val budget = cost(s) <= 2 and s.owned >= 0
  val holdsLease = all {
    pending == s.inFlight,
    s.borrowed implies s.cached,
    s.inFlight implies (s.phase == "checking" or s.phase == "draining"),
    if (s.phase == "idle") s.owned == 0 and not(s.borrowed)
    else s.owned == (if (s.borrowed) 1 else 2)
  }
  val committed = all {
    s.output.length() <= reference.length(),
    s.output.indices().forall(i => s.output[i] == reference[i]),
    s.cursor == s.output.length() + (if (s.inFlight) 1 else 0),
    s.cursor <= reference.length(),
    s.grammar == s.cursor,
    s.inFlight == (s.draft != -1)
  }
  val safe = budget and holdsLease and committed

  run rollbackTest = init.then(start(false)).then(submit(0)).then(complete)
    .expect(s.output == [1] and s.last == "replace" and safe)
  run drainTest = init.then(start(false)).then(submit(1)).then(cancel)
    .then(fence).expect(s.output == [] and safe).then(release).expect(cost(s) == 0)
  run reuseTest = init.then(start(false)).then(submit(1)).then(complete)
    .then(submit(0)).then(complete).then(submit(1)).then(complete)
    .then(finish).then(start(true)).expect(s.borrowed and safe)
    .then(cancel).then(release).then(evict).expect(cost(s) == 0)
}
