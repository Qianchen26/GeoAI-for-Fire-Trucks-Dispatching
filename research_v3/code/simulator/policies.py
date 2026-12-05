"""Dispatch policies: the functions that choose which unit to send to a run.

A policy sees one dispatch decision and names the unit to send. The simulator calls a policy as
policy(world, scenario, run, available_units, travel_s) and then draws the real travel of the chosen unit, so a policy
chooses only the unit and never changes any unit's travel. One policy is built in:
- closest_unit is the protocol: CAD sends the available unit of the run's class with the least modeled travel. When CAD
  ranks suppression units, it adds the call type's aerial penalty to the modeled travel of each aerial unit.
"""


def closest_unit(world, scenario, run, available_units, travel_s):
    """Return the protocol's unit, which is the available unit of the run's class with the least modeled travel to the call.

    An aerial unit (quint, tower, ladder or truck) is a suppression unit that also carries an aerial ladder. When the
    policy ranks the units, it adds the call type's aerial penalty to the modeled travel of each aerial unit, as CAD's
    choices in the record imply. The penalty changes only the ranking, not the travel of the unit that is sent. Units of
    other classes are never aerial, so for them the ranking is the modeled travel alone. When two units tie in the
    ranking, the policy sends the one listed first in the fleet table.

    Input
        world           : the dict from build_world; this policy reads world["aerial_indicator"], which maps each unit id
                          to 1.0 for an aerial unit and 0.0 otherwise (Series)
        scenario        : the calls being simulated (dict); this policy reads scenario["aerial_penalty"], which maps each
                          run row to the seconds added to an aerial unit's modeled travel (Series). For example, the
                          penalty is -260.0 on elevator calls of the engine table, so a quint ranks as if 260 s closer.
        run             : the run being dispatched (Series). It holds incident_id, unit_class, the record's unit_id and
                          the times of the call, dispatch, en route, arrival and clear, in seconds. run.name is the row label.
        available_units : the units of the run's class in service and free now (list of str), e.g. ["E1", "E2", "E4"]
        travel_s        : the modeled travel of each unit of the class from where it is now to this call, in seconds
                          (Series indexed by unit id). The value is NaN where the agency line or the unit's service
                          rules it out.
    Output
        The unit to send (str), for example "E62". The policy returns None when no available unit may go, and the run
        then waits until a unit of its class clears.
    Example
        closest_unit(world, world["record"], world["runs"].loc[0], ["E62", "E3"], travel_s) -> "E62"   # E62 is 257.05 s away
    """
    candidates = travel_s[available_units].dropna()
    if candidates.empty:
        return None
    ranked = candidates + (world["aerial_indicator"] * scenario["aerial_penalty"][run.name]).reindex(candidates.index, fill_value=0.0)
    return ranked.idxmin()
