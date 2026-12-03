"""
This module contains the Algorithm class.
"""

import copy
from qclab.constants import Constants


class Algorithm:
    """
    Algorithm class for defining and executing algorithm recipes.
    """

    def __init__(self, default_settings=None, settings=None):
        if settings is None:
            settings = {}
        if default_settings is None:
            default_settings = {}
        # Merge default settings with user-provided settings.
        settings = {**default_settings, **settings}
        # Construct a Constants object to hold settings.
        self.settings = Constants()
        # Put settings from the dictionary into the Constants object.
        for key, val in settings.items():
            setattr(self.settings, key, val)
        # Copy the recipes and output variables to ensure they are not shared
        # across instances.
        self.initialization_recipe = copy.deepcopy(self.initialization_recipe)
        self.update_recipe = copy.deepcopy(self.update_recipe)
        self.collect_recipe = copy.deepcopy(self.collect_recipe)

    initialization_recipe = []
    update_recipe = []
    collect_recipe = []

    def execute_recipe(self, sim, state, parameters, recipe):
        """
        Execute each Task in the given Recipe, in order.

        .. rubric:: Args

        sim: Simulation
            The Simulation object.
        state: dict
            The State object.
        parameters: dict
            The Parameters object.
        recipe: list
            The Recipe, a list of Tasks.

        .. rubric:: Returns

        state: dict
            The State object after executing the Recipe.
        parameters: dict
            The Parameters object after executing the Recipe.
        """
        for func in recipe:
            state, parameters = func(sim, state, parameters)
        return state, parameters

    def execute_recipe_sub_batch(self, sim, state, parameters, recipe, batch_size):
        """
        Execute each Task in the given Recipe, in order, for a sub-batch.

        The Tasks are executed with a copy of the Simulation object for the sub-batch
        (see ``Simulation.copy_sub_batch``), on a State object and a Parameters object
        holding only the sub-batch.

        .. rubric:: Args

        sim: Simulation
            The Simulation object.
        state: dict
            The State object of the sub-batch.
        parameters: dict
            The Parameters object of the sub-batch.
        recipe: list
            The Recipe, a list of Tasks.
        batch_size: int
            Number of trajectories in the sub-batch.

        .. rubric:: Returns

        state: dict
            The State object of the sub-batch after executing the Recipe.
        parameters: dict
            The Parameters object of the sub-batch after executing the Recipe.
        """
        return self.execute_recipe(
            sim.copy_sub_batch(batch_size), state, parameters, recipe
        )
