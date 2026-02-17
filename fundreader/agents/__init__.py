"""Specialized extraction agents.

Each agent is a deep module: one async function with a simple typed interface
that hides significant internal complexity. Agents receive immutable inputs
and return typed results. They do not share mutable state.
"""
