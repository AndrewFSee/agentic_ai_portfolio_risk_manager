#!/bin/bash
# =============================================================================
# Research Script Runner (Placeholder)
# =============================================================================
#
# This script is a placeholder for running research investigations.
# It does NOT call any external APIs or services.
#
# Usage:
#   ./scripts/run_research.sh <topic>
#
# Available Topics:
#   - robust_optimization
#   - risk_contribution
#   - kalman_filter
#   - cvar_constraint
#   - conformal_prediction
#   - covariance_shrinkage
#
# =============================================================================

set -e

echo "=============================================="
echo "Portfolio Construction Agent - Research Helper"
echo "=============================================="
echo ""

if [ -z "$1" ]; then
    echo "Usage: ./scripts/run_research.sh <topic>"
    echo ""
    echo "Available research topics:"
    echo "  robust_optimization    - Uncertainty sets for robust portfolio optimization"
    echo "  risk_contribution      - Convex formulations for risk contribution constraints"
    echo "  kalman_filter          - State-space model parameterization"
    echo "  cvar_constraint        - CVaR constraint formulation for CVXPY"
    echo "  conformal_prediction   - Conformal prediction intervals for uncertainty"
    echo "  covariance_shrinkage   - Ledoit-Wolf and other shrinkage estimators"
    echo ""
    echo "To start research, create a new file:"
    echo "  cp scripts/research_template.md docs/research/<topic>.md"
    echo ""
    exit 0
fi

TOPIC=$1

echo "Research Topic: $TOPIC"
echo ""

case $TOPIC in
    robust_optimization)
        echo "References:"
        echo "  - Goldfarb & Iyengar (2003) - Robust Portfolio Selection"
        echo "  - Ben-Tal & Nemirovski (2002) - Robust Optimization"
        echo "  - Fabozzi et al. (2007) - Robust Portfolio Optimization"
        echo ""
        echo "Key Questions:"
        echo "  1. How to construct uncertainty sets from model sigma?"
        echo "  2. Ellipsoidal vs box uncertainty sets?"
        echo "  3. How does robust formulation affect CVXPY problem structure?"
        echo ""
        echo "Code Location: src/optimizer/objective.py"
        ;;
    risk_contribution)
        echo "References:"
        echo "  - Maillard et al. (2010) - Risk Parity"
        echo "  - Spinu (2013) - Risk Contribution Optimization"
        echo "  - Roncalli (2013) - Risk Parity Portfolios"
        echo ""
        echo "Key Questions:"
        echo "  1. Can risk contribution be formulated convexly?"
        echo "  2. What approximations are acceptable?"
        echo "  3. How to handle negative weights with RC?"
        echo ""
        echo "Code Location: src/optimizer/constraints.py"
        ;;
    kalman_filter)
        echo "References:"
        echo "  - Durbin & Koopman (2012) - Time Series Analysis by State Space Methods"
        echo "  - Harvey (1990) - Forecasting with Unobserved Components"
        echo ""
        echo "Key Questions:"
        echo "  1. How to specify observation vs state noise variances?"
        echo "  2. Local level vs local linear trend model?"
        echo "  3. How to extract uncertainty from filter?"
        echo ""
        echo "Code Location: src/models/kalman_model.py"
        ;;
    cvar_constraint)
        echo "References:"
        echo "  - Rockafellar & Uryasev (2000) - CVaR Optimization"
        echo "  - Pflug & Römisch (2007) - Modeling, Measuring and Managing Risk"
        echo ""
        echo "Key Questions:"
        echo "  1. LP formulation for CVaR constraint"
        echo "  2. Sample-based vs parametric CVaR"
        echo "  3. How many scenarios needed?"
        echo ""
        echo "Code Location: src/optimizer/constraints.py"
        ;;
    conformal_prediction)
        echo "References:"
        echo "  - Vovk et al. (2005) - Algorithmic Learning in a Random World"
        echo "  - Romano et al. (2019) - Conformalized Quantile Regression"
        echo ""
        echo "Key Questions:"
        echo "  1. How to implement conformal prediction for return forecasts?"
        echo "  2. What coverage level to use?"
        echo "  3. How to update conformity scores efficiently?"
        echo ""
        echo "Code Location: src/models/base.py, src/signals/signal_engine.py"
        ;;
    covariance_shrinkage)
        echo "References:"
        echo "  - Ledoit & Wolf (2004) - Shrinkage Estimator for Covariance"
        echo "  - Chen et al. (2010) - Shrinkage Algorithms"
        echo ""
        echo "Key Questions:"
        echo "  1. Optimal shrinkage intensity?"
        echo "  2. Target matrix selection"
        echo "  3. Integration with sklearn.covariance"
        echo ""
        echo "Code Location: src/risk/covariance.py"
        ;;
    *)
        echo "Unknown topic: $TOPIC"
        echo "Run without arguments to see available topics."
        exit 1
        ;;
esac

echo ""
echo "=============================================="
echo "Next Steps:"
echo "  1. Create research document:"
echo "     cp scripts/research_template.md docs/research/${TOPIC}.md"
echo ""
echo "  2. Review the referenced papers"
echo ""
echo "  3. Update the code with findings"
echo "=============================================="
