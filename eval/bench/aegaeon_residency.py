"""Turn residency transaction; native block reload through the connector.

One engine belongs to one process. The caller supplies its registered elastic
pools. GPU effects and free-memory fit need a separate function receipt.
"""


class TurnResidency:
    def __init__(self, stepper, pools):
        if not stepper.core.vllm_config.model_config.enable_sleep_mode:
            raise ValueError('Weights must use the native sleep-enabled allocator')
        self.stepper, self.pools = stepper, tuple(pools)
        self.parked = False
        self.weights_parked = False

    def park(self, sleep_weights=True):
        from eval.bench.aegaeon_connector import capture_worker
        with self.stepper._lock:
            if self.parked:
                if sleep_weights and not self.weights_parked:
                    self.stepper.core.model_executor.sleep(1)
                    self.weights_parked = True
                return
            if self.stepper._stepping:
                raise RuntimeError('Cannot park inside an execution step')
            core, scheduler = self.stepper.core, self.stepper.scheduler
            # Synchronizes the worker while retaining all native request state.
            core.pause_scheduler(mode='keep', clear_cache=False)
            try:
                live_ids = tuple(scheduler.requests)
                entries = []
                for request in scheduler.requests.values():
                    tokens = request.num_computed_tokens
                    if tokens:
                        groups = scheduler.kv_cache_manager.get_blocks(request.request_id).get_block_ids()
                        if len(groups) != 1:
                            raise ValueError('Unexpected checkpoint KV group count')
                        entries.append((request.request_id, tokens, tuple(groups[0])))
                # Workers retain CPU bytes. Only metadata crosses the executor RPC.
                replies = core.model_executor.collective_rpc(capture_worker, args=(entries,live_ids))
                expected = {key:value for key,value in scheduler.connector.catalog.items() if key in live_ids}
                expected.update({request_id:tokens for request_id,tokens,blocks in entries})
                if not replies or any(reply != expected for reply in replies):
                    raise RuntimeError('Incomplete worker checkpoint; original KV still owned')
            except Exception:
                # Capture did not free any original KV. Resume the unchanged
                # engine rather than leaving it paused after a failed backup.
                core.resume_scheduler()
                raise
            scheduler.connector.publish_checkpoints(entries,live_ids)
            # Release only after all workers acknowledge the completed capture.
            # Keep the connector snapshots; default EngineCore.sleep clears them.
            if not core.reset_prefix_cache(reset_running_requests=True, reset_connector=False):
                raise RuntimeError('Native KV blocks were not released')
            for pool in self.pools:
                pool.page_allocator.stop_prealloc_thread()
                pool.trim()
            if sleep_weights:
                core.model_executor.sleep(1)
                self.weights_parked = True
            self.parked = True

    def wake(self):
        with self.stepper._lock:
            if not self.parked:
                return
            core = self.stepper.core
            # Restores weights and resumes the native scheduler. Its connector
            # allocates new KV blocks and loads them before dependent execution.
            if self.weights_parked:
                core.wake_up()
            else:
                core.resume_scheduler()
            for pool in self.pools:
                pool.page_allocator.start_prealloc_thread()
            self.parked = False
            self.weights_parked = False
