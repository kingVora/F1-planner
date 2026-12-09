"""Grand Prix Trip Planner MCP server.

Layers (start reading at server.py):
  Entry point:     server.py (registers the tools; keep it thin)
  Tools:           race_weekend, weather, trip_window, circuits, travel, fx, budget
  Shared helpers:  openf1, http, cache, errors, validate, geo
  Data and models: circuits.json, budget_models
"""
