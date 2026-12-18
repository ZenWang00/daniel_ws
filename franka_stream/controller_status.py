"""Read-only, asynchronous controller health checks on an existing ROS node."""
import threading
import time


class ControllerStatus:
    def __init__(self, node, name='cartesian_stream_controller', *, period=.25,
                 max_age=1., startup_timeout=3.):
        from controller_manager_msgs.srv import ListControllers

        if not 0 < period < max_age or startup_timeout <= 0:
            raise ValueError('Controller status polling requires positive timeouts')
        self.node=node
        self.name=name
        self.period=period
        self.max_age=max_age
        self.startup_timeout=startup_timeout
        self.service_type=ListControllers
        self.lock=threading.Lock()
        self.client=self.timer=self.pending=None
        self.requested_at=self.confirmed_at=None
        self.state=self.error=None
        self.closed=False

    def __enter__(self):
        try:
            self.client=self.node.create_client(self.service_type, '/controller_manager/list_controllers')
            self.timer=self.node.create_timer(self.period,self._poll)
            self._poll()
            deadline=time.monotonic()+self.startup_timeout
            while True:
                with self.lock:
                    answered=self.confirmed_at is not None or self.error is not None
                if answered:
                    self.check()
                    return self
                if time.monotonic()>=deadline:
                    raise RuntimeError(f'Controller status unavailable: no response confirming {self.name} active')
                time.sleep(.01)
        except BaseException:
            self.close()
            raise

    def _poll(self):
        with self.lock:
            if self.closed or self.error is not None:
                return
            now=time.monotonic()
            if self.pending is not None:
                if now-self.requested_at>self.max_age:
                    self.error=f'Controller status request expired for {self.name}'
                return
            try:
                if not self.client.service_is_ready():
                    return
                future=self.client.call_async(self.service_type.Request())
            except Exception as exc:
                self.error=f'Controller status query failed for {self.name}: {exc}'
                return
            self.pending=future
            self.requested_at=now
        # Register outside the lock: an already-completed future can invoke the
        # callback immediately in this thread.
        future.add_done_callback(self._received)

    def _received(self, future):
        with self.lock:
            if self.closed or future is not self.pending:
                return
            self.pending=None
            try:
                response=future.result()
                matches=[item for item in response.controller if item.name==self.name]
                if len(matches)!=1:
                    self.error=f'Controller {self.name} missing from controller manager response'
                    return
                self.state=matches[0].state
                # Age includes request latency; a late response cannot make an
                # old controller state appear newly confirmed.
                self.confirmed_at=self.requested_at
                if self.state!='active':
                    self.error=f'Controller {self.name} is {self.state}; target output stopped'
                elif time.monotonic()-self.confirmed_at>self.max_age:
                    self.error=f'Controller status response expired for {self.name}'
            except Exception as exc:
                self.error=f'Controller status query failed for {self.name}: {exc}'

    def check(self):
        """Check cached state only; never wait for a service in the control loop."""
        with self.lock:
            if self.closed:
                raise RuntimeError('Controller status watcher is closed')
            if self.error is not None:
                raise RuntimeError(self.error)
            if self.confirmed_at is None:
                raise RuntimeError(f'Controller status unavailable for {self.name}')
            age=time.monotonic()-self.confirmed_at
            if age>self.max_age:
                raise RuntimeError(f'Controller status expired for {self.name}: last query {age:.2f} s ago')
            return dict(state=self.state,age_s=age)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed=True
            future=self.pending
            self.pending=None
            timer,client=self.timer,self.client
        if timer is not None:
            timer.cancel()
            self.node.destroy_timer(timer)
        if future is not None and not future.done():
            future.cancel()
        if client is not None:
            self.node.destroy_client(client)

    def __exit__(self,*args):
        self.close()
