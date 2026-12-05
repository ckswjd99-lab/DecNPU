"""Consumer (compute worker) count of a plan, one rule for every generator and simulator.

The runtime counts consumers as ctx->n_threads - 1 where ctx->n_threads includes the DMA agent thread:
  v79 (6 HVX contexts): the agent is the 6th HVX context            -> plan threads.n 6, consumers 5
  v75 (4 HVX contexts): the agent is a scalar thread beyond them (threads.agentx) -> plan threads.n 4, consumers 4
So the number is NOT `threads.n - 1` on v75. The plan states it as `threads.consumers`; md-plan.cpp lints
consumers == n - (agentx ? 0 : 1). A plan without the key gets the derived count (the Llama plans and the legacy v79 Qwen plans carry no key).
"""

def consumers(plan):
    T = plan['threads']
    n = T['n']; ax = bool(T.get('agentx', False))
    want = n - (0 if ax else 1)
    if 'consumers' in T:
        if T['consumers'] != want:
            raise SystemExit('plan %s: threads.consumers %r != n %d - (agentx ? 0 : 1) = %d' % (plan.get('name'), T['consumers'], n, want))
        return T['consumers']
    return want        # no key: the count follows from n and agentx (the rule above); the Llama plans (v79 n 6, v75 n 4 with agentx) never carried the key
