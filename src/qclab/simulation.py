"""
This module contains the Simulation class.
"""

import copy
import logging
import numpy as np
from qclab.constants import Constants

logger = logging.getLogger(__name__)


class Simulation:
    """
    Simulation class for holding simulation components.
    """

    def __init__(self, settings=None):
        if settings is None:
            settings = {}
        self.default_settings = {
            "tmax": 10.0,
            "dt_update": 0.001,
            "dt_collect": 0.1,
            "num_trajs": 100,
            "batch_size": 25,
            "progress_bar": True,
            "debug": False,
        }
        # Merge default settings with user-provided settings.
        settings = {**self.default_settings, **settings}
        # Construct a Constants object to hold settings.
        self.settings = Constants()
        # Put settings from the dictionary into the Constants object.
        for key, val in settings.items():
            setattr(self.settings, key, val)
        # Set the initial algorithm and model to None.
        self.algorithm = None
        self.model = None
        # Initialize a dictionary to hold the initial state.
        self.initial_state = {}

    def execute_task_sub_batch(self, task, state, parameters, batch_size):
        """
        Execute a Task for a sub-batch of trajectories.

        The Task is executed with a copy of the Simulation object whose settings have
        ``batch_size`` set to the number of trajectories in the sub-batch, on a State
        object and a Parameters object holding only the sub-batch. The copy shares the
        Model and Algorithm objects with the Simulation object, whose settings are left
        unchanged.

        .. rubric:: Args

        task: callable
            The Task.
        state: dict
            The State object of the sub-batch.
        parameters: dict
            The Parameters object of the sub-batch.
        batch_size: int
            Number of trajectories in the sub-batch.

        .. rubric:: Returns

        state: dict
            The State object of the sub-batch after executing the Task.
        parameters: dict
            The Parameters object of the sub-batch after executing the Task.
        """
        sub_batch_sim = copy.copy(self)
        sub_batch_sim.settings = copy.copy(self.settings)
        sub_batch_sim.settings.batch_size = batch_size
        return task(sub_batch_sim, state, parameters)

    def initialize_timesteps(self):
        """
        Initialize the timesteps for the simulation based on the parameters.

        Adjusts ``dt_collect`` to be smallest integer multiple of ``dt_update`` that is nonzero.
        Then adjusts ``tmax`` to be the closest integer multiple of ``dt_collect``.
        """
        tmax = self.settings.get("tmax")
        dt_update = self.settings.get("dt_update")
        dt_collect = self.settings.get("dt_collect")

        logger.info(
            "Initializing timesteps with tmax=%s, dt_update=%s, dt_collect=%s",
            tmax,
            dt_update,
            dt_collect,
        )

        # dt_collect_n is the number of update timesteps that defines a collect
        # timestep.
        dt_collect_n = np.round(dt_collect / dt_update).astype(int)
        if dt_collect_n == 0:
            dt_collect_n = 1
            dt_collect = dt_update
            logger.warning(
                "dt_update is greater than dt_collect, setting dt_collect to dt_update."
            )

        # tmax_n is the number of update timesteps that defines the total
        # simulation time.
        self.settings.tmax_n = np.round(tmax / dt_collect).astype(int) * dt_collect_n
        self.settings.tmax = self.settings.tmax_n * dt_update
        self.settings.dt_collect_n = dt_collect_n
        self.settings.dt_collect = dt_collect_n * dt_update
        # t_update is the update time array for the simulation.
        self.settings.t_update = np.arange(0, self.settings.tmax_n + 1, 1) * dt_update
        # t_update_n is the update time array in terms of the number of update steps.
        self.settings.t_update_n = np.arange(0, self.settings.tmax_n + 1, 1)
        # t_collect_n is the collect time array for the simulation in terms of
        # the number of update steps.
        self.settings.t_collect_n = np.arange(
            0,
            self.settings.tmax_n + self.settings.dt_collect_n,
            self.settings.dt_collect_n,
        )
        # t_collect is the collect time array for the simulation.
        self.settings.t_collect = self.settings.t_collect_n * dt_update

        logger.info(
            "Initialization finished with tmax=%s, dt_update=%s, dt_collect=%s",
            self.settings.tmax,
            self.settings.get("dt_update"),
            self.settings.dt_collect,
        )
