from abc import ABCMeta
from typing import Callable
from ..meta_class import Singleton

class EventAbstract(metaclass=ABCMeta):
    def __init__(self, source: object):
        self.source = source

class EventBus(metaclass=Singleton):
    def __init__(self):
        self._subscribers: dict[EventAbstract.__class__, list[Callable]] = {}

    def register(self, event_type, callback):
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        self._subscribers[event_type].append(callback)

    def unregister(self, event_type, callback):
        if event_type in self._subscribers:
            self._subscribers[event_type].remove(callback)

    def send(self, event: EventAbstract):
        event_type = type(event)
        if event_type in self._subscribers:
            for callback in self._subscribers[event_type]:
                callback(event)