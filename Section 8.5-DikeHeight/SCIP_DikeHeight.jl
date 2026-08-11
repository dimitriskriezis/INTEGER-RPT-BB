using LinearAlgebra, Statistics, StatsBase, Distributions, JuMP, DelimitedFiles
using Gurobi, Random, Ipopt, Mosek, MosekTools, Convex, SCS, SCIP, CSV, DataFrames


function solve_problem(t,a,a1,delta,lmbd,theta,beta,c,b,T)
    K = size(t, 1) - 2
    m1 = Model(SCIP.Optimizer)
    set_optimizer_attribute(m1, "display/verblevel", 0)
    set_optimizer_attribute(m1, "limits/time", 3600)
    set_optimizer_attribute(m1, "limits/gap", 1e-4)

    @variable(m1, x[1:K+1]>=0, Int)
    @variable(m1, h[1:K+1]>=0)
    @variable(m1, z)

    for k in 1:K+1
        @constraint(m1, sum(x[i] for i in 1:k) == h[k])
    end

    @NLconstraint(m1, sum((c+b*x[k])*exp(lmbd*h[k] - delta*t[k]) for k in 1:K+1) + sum(a[k]*exp(-theta*h[k]) for k in 1:K+1) + a1*exp(beta*T-theta * h[K+1]) <= z)
    @objective(m1, Min, z)
                        

    optimize!(m1)
    println(termination_status(m1))

    if termination_status(m1) == MOI.OPTIMAL || termination_status(m1) == MOI.SLOW_PROGRESS

        obj_val = objective_value(m1)
    elseif termination_status(m1) == MOI.TIME_LIMIT && has_values(m1)
        obj_val = objective_value(m1)
    else
        obj_val = 1e18
    end

    return obj_val
end


######################   Experiments   #############################

δ = 1e-4
use_lmi = true

obj_vals_total = []
times_total = []
tree_depths_total = []

# parameters for 10 dike rings
α = 0.033027
c = 16.6939
b = 0.6258
λ = 0.0014
ζ = 0.003774
η = 0.32
S0 = 1564.9/2270
γ = 0.02
δ_dh = 0.04
T = 300
θ = α - ζ
β1 = α*η + γ
β = β1 - δ_dh
#25
t25_10 = false
if t25_10
    t = [0,25,50,75,100,125,150,175,200,225,250,275,T]
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    C, d = zeros(K+1,K+1) + I, 300*ones(K+1)
    t1 = time_ns()
    obj_opt  = solve_problem(t,α,α1,δ_dh,λ,θ,β,c,b,T)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, obj_opt)
    push!(times_total, total_time)
    println(obj_opt)
    println(total_time)
end


#50
t50_10 = false
if t50_10
    t = [0,50,100,150,200,250,T]
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    C, d = zeros(K+1,K+1) + I, 300*ones(K+1)
    t1 = time_ns()
    obj_opt  = solve_problem(t,α,α1,δ_dh,λ,θ,β,c,b,T)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, obj_opt)
    push!(times_total, total_time)
    println(obj_opt)
    println(total_time)
end

# irregular
tir_10 = false
if tir_10
    t = [0,20,50,90,130,155,180,210,255,270,T]
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    C, d = zeros(K+1,K+1) + I, 300*ones(K+1)
    t1 = time_ns()
    obj_opt  = solve_problem(t,α,α1,δ_dh,λ,θ,β,c,b,T)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, obj_opt)
    push!(times_total, total_time)
    println(obj_opt)
    println(total_time)
end

# parameters for 15 dike rings
α = 0.0502
c = 125.6422
b = 1.1268
λ = 0.0098
ζ = 0.003764
η = 0.76
S0 = 11810.4/729
γ = 0.02
δ_dh = 0.04
T = 300
θ = α - ζ
β1 = α*η + γ
β = β1 - δ_dh

#25
t25_15 = false
if t25_15
    t = [0,25,50,75,100,125,150,175,200,225,250,275,T]
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    C, d = zeros(K+1,K+1) + I, 300*ones(K+1)
    t1 = time_ns()
    obj_opt  = solve_problem(t,α,α1,δ_dh,λ,θ,β,c,b,T)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, obj_opt)
    push!(times_total, total_time)
    println(obj_opt)
    println(total_time)
end
#50
t50_15 = false
if t50_15
    t = [0,50,100,150,200,250,T]
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    C, d = zeros(K+1,K+1) + I, 300*ones(K+1)
    t1 = time_ns()
    obj_opt  = solve_problem(t,α,α1,δ_dh,λ,θ,β,c,b,T)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, obj_opt)
    push!(times_total, total_time)
    println(obj_opt)
    println(total_time)
end
tir_15 = false
# irregular
if tir_15
    t = [0,20,50,90,130,155,180,210,255,270,T]
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    C, d = zeros(K+1,K+1) + I, 300*ones(K+1)
    t1 = time_ns()
    obj_opt  = solve_problem(t,α,α1,δ_dh,λ,θ,β,c,b,T)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, obj_opt)
    push!(times_total, total_time)
    println(obj_opt)
    println(total_time)
end


# parameters dikering 16
α = 0.0574
c = 324.6287
b = 2.1304
λ = 0.01
ζ = 0.002032
η = 0.76
S0 = 22656.5/906
γ = 0.02
δ_dh = 0.04
T = 300
θ = α - ζ
H0 = 0;
delta2 = 0.04
delta1 = 0.04
β1 = α*η + γ
β = β1 - δ_dh


#25
t25_16 = false
if t25_16
    t = [0,25,50,75,100,125,150,175,200,225,250,275,T]
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    C, d = zeros(K+1,K+1) + I, 300*ones(K+1)
    t1 = time_ns()
    obj_opt  = solve_problem(t,α,α1,δ_dh,λ,θ,β,c,b,T)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, obj_opt)
    push!(times_total, total_time)
    println(obj_opt)
    println(total_time)
end

#50
t50_16 = false
if t50_16
    t = [0,50,100,150,200,250,T]
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    C, d = zeros(K+1,K+1) + I, 300*ones(K+1)
    t1 = time_ns()
    obj_opt  = solve_problem(t,α,α1,δ_dh,λ,θ,β,c,b,T)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, obj_opt)
    push!(times_total, total_time)
    println(obj_opt)
    println(total_time)
end
# irregular
tir_16 = true
if tir_16
    t = [0,20,50,90,130,155,180,210,255,270,T]
    K = size(t)[1] - 2
    α = [(S0/β)*(exp(β*t[k+1]) - exp(β*t[k])) for k in 1:K+1]
    α1 = S0/δ_dh
    C, d = zeros(K+1,K+1) + I, 300*ones(K+1)
    t1 = time_ns()
    obj_opt  = solve_problem(t,α,α1,δ_dh,λ,θ,β,c,b,T)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, obj_opt)
    push!(times_total, total_time)
    println(obj_opt)
    println(total_time)
end
