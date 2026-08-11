using LinearAlgebra, Statistics, StatsBase, Distributions, JuMP, DelimitedFiles
using Gurobi, Random, Ipopt, Mosek, MosekTools, Convex, SCS, SCIP, CSV, DataFrames

function scip_lse_binary(C,d,binary_indices)
    L, n = size(C)
    m1 = Model(SCIP.Optimizer)
    set_optimizer_attribute(m1, "display/verblevel", 0)
    set_optimizer_attribute(m1, "limits/time", 3600)
    set_optimizer_attribute(m1, "limits/gap", 1e-4)
    x = Vector{VariableRef}(undef, n)
    for i in 1:n
        if i in binary_indices
            x[i] = @variable(m1, binary=true)  # Binary variable
        else
            x[i] = @variable(m1)  # Continuous variable
            @constraint(m1, x[i] >= 0)
        end
    end
    @variable(m1, t)
    @constraint(m1, C*x .<= d)
    @NLconstraint(m1, log(sum(exp(x[i]) for i in 1:n)) == t)
    @objective(m1, Max, t)
    optimize!(m1)
    if termination_status(m1) == MOI.OPTIMAL || termination_status(m1) == MOI.SLOW_PROGRESS
        obj_val = objective_value(m1)
    elseif termination_status(m1) == MOI.TIME_LIMIT && has_values(m1)
        obj_val = objective_value(m1)
    else
        obj_val = 1e18
    end
    return obj_val
end





#######################     Experiments     ##########################

binary_indices = [1,2,3]

obj_vals_total = []
times_total = []
tree_depths_total = []

# Instance 1
n = 10
C_mat = CSV.read("LogSumExp_C_10_20.csv", DataFrame, header = false)
d_mat = CSV.read("LogSumExp_d_10_20.csv", DataFrame, header = false)
C_mat = convert(Matrix, C_mat[:,:])
d_mat = convert(Matrix, d_mat[:,:])
obj_vals, times = [], [], []
i, cnt = 1, 1
while i < 10*n
    C = C_mat[:,i:i+n-1]
    d = d_mat[:,cnt]
    t1 = time_ns()
    obj_opt = scip_lse_binary(C,d,binary_indices)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals,obj_opt)
    push!(times,total_time)
    i += n
    cnt += 1
end
push!(obj_vals_total, mean(obj_vals))
push!(times_total, mean(times))


# Instance 3
n = 10
C_mat = CSV.read("LogSumExp_C_10_100.csv", DataFrame, header = false)
d_mat = CSV.read("LogSumExp_d_10_100.csv", DataFrame, header = false)
C_mat = convert(Matrix, C_mat[:,:])
d_mat = convert(Matrix, d_mat[:,:])
obj_vals, times = [], [], []
i, cnt = 1, 1
while i < 10*n
    C = C_mat[:,i:i+n-1]
    d = d_mat[:,cnt]
    t1 = time_ns()
    obj_opt = scip_lse_binary(C,d,binary_indices)
    t2 = time_ns()
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals,obj_opt)
    push!(times,total_time)
    i += n
    cnt += 1
end
push!(obj_vals_total, mean(obj_vals))
push!(times_total, mean(times))
