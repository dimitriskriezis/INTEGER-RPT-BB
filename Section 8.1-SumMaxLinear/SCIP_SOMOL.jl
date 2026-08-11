using LinearAlgebra, Statistics, StatsBase, Distributions, JuMP, DelimitedFiles
using Gurobi, Random, Ipopt, Mosek, MosekTools, Convex, SCS, SCIP, CSV, DataFrames

function solve_problem_X1(A, b, C, d, m, K)
    L,n = size(C)
    m1 = Model(SCIP.Optimizer)
    # set_optimizer_attribute(m1, "display/verblevel", 0)
    set_optimizer_attribute(m1, "limits/time", 3600)
    set_optimizer_attribute(m1, "limits/gap", 1e-4)
    @variable(m1, x[1:n]>=0)
    @variable(m1, y[1:m*K]>=0)
    mid = Int64(floor(n/2))
    for i in 1:mid
        set_integer(x[i])
    end
    for i in 1:Int64(size(C, 1))
        @constraint(m1, sum(C[i, j] * x[j] for j in 1:n) <= d[i])
    end

    counter = 1 
    for k in 1:K
        @constraint(m1, sum(y[q] for q in counter:counter + m - 1) == 1)
        counter += m
    end
    @objective(m1, Max, sum((sum(A[k,q]*x[k] for k in 1:n) + b[q]) * y[q] for q in 1:m*K))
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

function solve_problem_X2(A, b, C, d, α, m, K)
    L,n = size(C)
    m1 = Model(SCIP.Optimizer)
    set_optimizer_attribute(m1, "display/verblevel", 0)
    set_optimizer_attribute(m1, "limits/time", 3600)
    set_optimizer_attribute(m1, "limits/gap", 1e-4)
    @variable(m1, x[1:n]>=0)
    @variable(m1, y[1:m*K]>=0)
    @variable(m1, t>=0)    
    mid = Int64(floor(n/2))
    for i in 1:mid
        set_integer(x[i])
    end

    for i in 1:Int64(size(C, 1))
        @constraint(m1, sum(C[i, j] * x[j] for j in 1:n) <= d[i])
    end
    @NLconstraint(m1, t == log(sum(exp(x[j]) for j in 1:n)))
    @constraint(m1, t <= α)
    counter = 1 
    for k in 1:K
        @constraint(m1, sum(y[q] for q in counter:counter + m - 1) == 1)
        counter += m
    end
    @objective(m1, Max, sum((sum(A[k,q]*x[k] for k in 1:n) + b[q]) * y[q] for q in 1:m*K))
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


######################     Experiments      ########################

δ = 1e-4

run_rptbb_x1 = true
run_rptbb_x2 = false


obj_vals_total = []
times_total = []
tree_depths_total = []


# instance 1
n, L, m, K, α, c, M = 5, 5, 5, 1, 3, 6, 100
A = CSV.read("../Data/SOMOL/RPTproblem1.csv", DataFrame, header=false)
A = Matrix(A[:,:])
b = zeros(size(A)[1])
C = zeros(n,n) + I
d = [n/i for i in 1:n]
L = 1
Jl = 5
if run_rptbb_x1
    t1 = time_ns()
    obj = solve_problem_X1(A',b,C,d,m,K)
    t2 = time_ns()
end
if run_rptbb_x2
    t1 = time_ns()
    obj = solve_problem_X2(A',b,C,d,α,m,K)
    t2 = time_ns()
end

if run_rptbb_x1 || run_rptbb_x2
    total_time = (t2-t1)*10^(-9)
    push!(obj_vals_total, -obj)
    println(obj, " ", total_time)
end

exit()
# instance 1a
run_rptbb_x1a = true
run_rptbb_x2a = false
A_mat = CSV.read("../Data/SOMOL/RPTproblem1aAA.csv", DataFrame, header=false)
A_mat = Matrix(A_mat[:,:])
times, obj_vals = [], []
i = 1
while i < 5*n
    A = A_mat[:,i:i+n-1]
    t1 = 0
    t2 = 0
    obj = 0
    if run_rptbb_x1a
        t1 = time_ns()
        obj = solve_problem_X1(A',b,C,d,m,K)
        t2 = time_ns()
    end
    if run_rptbb_x2a
        t1 = time_ns()
        obj = solve_problem_X2(A',b,C,d,α,m,K)
        t2 = time_ns()
    end

    total_time = (t2-t1)*10^(-9)
    push!(times,total_time)
    push!(obj_vals,obj)
    global i += n
end
if run_rptbb_x1a || run_rptbb_x2a
    push!(obj_vals_total, mean(obj_vals))
    push!(times_total, mean(times))
end

# instance 2
run_rptbb_x1 = false
run_rptbb_x2 = false
run_rptbb_x3 = false
n, L, m, K, α, c, M = 5, 5, 5, 10, 3, 6, 100
A = CSV.read("../Data/SOMOL/RPTproblem2.csv", DataFrame, header=false)
A = Matrix(A[:,:])
b = zeros(size(A)[1])
C = zeros(n,n) + I
d = [n/i for i in 1:n]
L = 10
Jl = 5
if run_rptbb_x1
    t1 = time_ns()
    obj = solve_problem_X1(A',b,C,d, m, K)
    t2 = time_ns()
end
if run_rptbb_x2
    t1 = time_ns()
    obj = solve_problem_X2(A',b,C,d,α,m,K)
    t2 = time_ns()
end
if run_rptbb_x3
    t1 = time_ns()
    x_opt, obj_opt, depth = rpt_bb_somol_X3_binary(A',b,C,d,c,m,K,δ,use_lmi)
    t2 = time_ns()
end
# total_time = (t2-t1)*10^(-9)
# push!(obj_vals_total, -obj_opt)
# push!(times_total, total_time)
# if run_rptbb_x1 || run_rptbb_x2
#     push!(tree_depths_total, depth)
# end
# println(obj, " ", (t2 - t1)*10^(-9))


# instance 2a
run_rptbb_x1a = true
run_rptbb_x2a = false
A_mat = CSV.read("../Data/SOMOL/RPTproblem2aAA.csv", DataFrame, header=false)
A_mat = Matrix(A_mat[:,:])
b = zeros(size(A_mat)[1])
C = zeros(n,n) + I
d = [n/i for i in 1:n]
times, obj_vals = [], []
i = 1
while i < 5*n
    A = A_mat[:,i:i+n-1]
    t1 = 0
    t2 = 0
    obj = 0
    if run_rptbb_x1a
        t1 = time_ns()
        obj = solve_problem_X1(A',b,C,d,m,K)
        t2 = time_ns()
    end
    if run_rptbb_x2a
        t1 = time_ns()
        obj = solve_problem_X2(A',b,C,d,α,m,K)
        t2 = time_ns()
    end

    total_time = (t2-t1)*10^(-9)
    push!(times,total_time)
    push!(obj_vals,obj)
    global i += n
end
if run_rptbb_x1a || run_rptbb_x2a
    push!(obj_vals_total, mean(obj_vals))
    push!(times_total, mean(times))
end


# instance 3
run_rptbb_x1 = false
run_rptbb_x2 = false
run_rptbb_x3 = false

n, L, m, K, α, c, M = 20, 5, 10, 10, 11, 25, 1000
A = CSV.read("../Data/SOMOL/RPTproblem3.csv", DataFrame, header=false)
A = Matrix(A[:,:])
b = zeros(size(A)[1])
C = zeros(n,n) + I
d = [n/i for i in 1:n]
L = 10
Jl = 10
if run_rptbb_x1
    t1 = time_ns()
    obj = solve_problem_X1(A',b,C,d,m,K)
    t2 = time_ns()
end
if run_rptbb_x2
    t1 = time_ns()
    obj = solve_problem_X2(A',b,C,d,α,m,K)
    t2 = time_ns()
end
if run_rptbb_x3
    t1 = time_ns()
    x_opt, obj_opt, depth = rpt_bb_somol_X3(A',b,C,d,c,m,K,δ,use_lmi)
    t2 = time_ns()
end


# instance 3a
run_rptbb_x1a = true
run_rptbb_x2a = false
A_mat = CSV.read("../Data/SOMOL/RPTproblem3aAA.csv", DataFrame, header=false)
A_mat = Matrix(A_mat[:,:])
times, obj_vals = [], []
i = 1
while i < 5*n
    A = A_mat[:,i:i+n-1]
    t1 = 0
    t2 = 0
    obj = 0
    if run_rptbb_x1a
        t1 = time_ns()
        obj = solve_problem_X1(A',b,C,d,m,K)
        t2 = time_ns()
    end
    if run_rptbb_x2a
        t1 = time_ns()
        obj = solve_problem_X2(A',b,C,d,α,m,K)
        t2 = time_ns()
    end

    total_time = (t2-t1)*10^(-9)
    push!(times,total_time)
    push!(obj_vals,obj)
    global i += n
end
if run_rptbb_x1a || run_rptbb_x2a
    push!(obj_vals_total, mean(obj_vals))
    push!(times_total, mean(times))
end



# println(obj, " ", (t2 - t1)*10^(-9))
run_rptbb_x1 = false
run_rptbb_x2 = false
run_rptbb_x3 = false

# instance 4
n, L, m, K, α, c, M = 10, 10, 5, 2, 3, 7, 1000
A = CSV.read("../Data/SOMOL/RPTproblem7A.csv", DataFrame, header=false)
b = CSV.read("../Data/SOMOL/RPTproblem7b.csv", DataFrame, header=false)
C = CSV.read("../Data/SOMOL/RPTproblem7matrixD.csv", DataFrame, header=false)
d = CSV.read("../Data/SOMOL/RPTproblem7D.csv", DataFrame, header=false)
A = Matrix(A[:,:])
b = [b[i,1] for i in 1:10]
C = Matrix(C[:,:])
d = [d[i,1] for i in 1:10]
L = 2
Jl = 5
if run_rptbb_x1
    t1 = time_ns()
    obj = solve_problem_X1(A',b,C,d,m,K)
    t2 = time_ns()
end
if run_rptbb_x2
    t1 = time_ns()
    obj = solve_problem_X2(A',b,C,d,α,m,K)
    t2 = time_ns()
end
if run_rptbb_x3
    t1 = time_ns()
    x_opt, obj_opt, depth = rpt_bb_somol_X3(A',b,C,d,c,m,K,δ,use_lmi)
    t2 = time_ns()
end
# println(obj, " ", (t2 - t1)*10^(-9))

# total_time = (t2-t1)*10^(-9)
# push!(obj_vals_total, -obj_opt)
# push!(times_total, total_time)
# if run_rptbb_x1 || run_rptbb_x2
#     push!(tree_depths_total, depth)
# end


# instance 4a
run_rptbb_x1a = true
run_rptbb_x2a = false
A_mat = CSV.read("../Data/SOMOL/RPTproblem7aAA.csv", DataFrame, header=false)
b_mat = CSV.read("../Data/SOMOL/RPTproblem7abb.csv", DataFrame, header=false)
C_mat = CSV.read("../Data/SOMOL/RPTproblem7aDD.csv", DataFrame, header=false)
d_mat = CSV.read("../Data/SOMOL/RPTproblem7addvector.csv", DataFrame, header=false)
A_mat = Matrix(A_mat[:,:])
b_mat = Matrix(b_mat[:,:])
C_mat = Matrix(C_mat[:,:])
d_mat = Matrix(d_mat[:,:])
times, obj_vals = [], []
i = 1
while i < 5*n
    A = A_mat[:,i:i+n-1]
    t1 = 0
    t2 = 0
    obj = 0
    if run_rptbb_x1a
        t1 = time_ns()
        obj = solve_problem_X1(A',b,C,d,m,K)
        t2 = time_ns()
    end
    if run_rptbb_x2a
        t1 = time_ns()
        obj = solve_problem_X2(A',b,C,d,α,m,K)
        t2 = time_ns()
    end

    total_time = (t2-t1)*10^(-9)
    push!(times,total_time)
    push!(obj_vals,obj)
    global i += n
end
if run_rptbb_x1a || run_rptbb_x2a
    push!(obj_vals_total, mean(obj_vals))
    push!(times_total, mean(times))
end



run_rptbb_x1 = false
run_rptbb_x2 = false
run_rptbb_x3 = false
# instance 5
n, L, m, K, α, c, M = 20, 10, 10, 10, 5, 30, 1000
C1 = [-3,7,0,-5,1,1,0,2,-1,1]
C2 = [7,0,-5,1,1,0,2,-1,-1,1]
C3 = [0,-5,1,1,0,2,-1,-1,-9,1]
C4 = [-5,1,1,0,2,-1,-1,-9,3,1]
C5 = [1,1,0,2,-1,-1,-9,3,5,1]
C6 = [1,0,2,-1,-1,-9,3,5,0,1]
C7 = [0,2,-1,-1,-9,3,5,0,0,1]
C8 = [2,-1,-1,-9,3,5,0,0,1,1]
C9 = [-1,-1,-9,3,5,0,0,1,7,1]
C10 = [-1,-9,3,5,0,0,1,7,-7,1]
C11 = [-9,3,5,0,0,1,7,-7,4,1]
C12 = [3,5,0,0,1,7,-7,-4,-6,1]
C13 = [5,0,0,1,7,-7,-4,-6,-3,1]
C14 = [0,0,1,7,-7,-4,-6,-3,7,1]
C15 = [0,1,7,-7,-4,-6,-3,7,0,1]
C16 = [1,7,-7,-4,-6,-3,7,0,-5,1]
C17 = [7,-7,-4,-6,-3,7,0,-5,1,1]
C18 = [-7,-4,-6,-3,7,0,-5,1,1,1]
C19 = [-4,-6,-3,7,0,-5,1,1,0,1]
C20 = [-6,-3,7,0,-5,1,1,0,2,1]
C = hcat(C1,C2,C3,C4,C5,C6,C7,C8,C9,C10,C11,C12,C13,C14,C15,C16,C17,C18,C19,C20)
d = [-5,2,-1,-3,5,4,-1,0,9,40]
A = CSV.read("../Data/SOMOL/RPTproblem11A.csv", DataFrame, header=false)
b = CSV.read("../Data/SOMOL/RPTproblem11b.csv", DataFrame, header=false)
A = Matrix(A[:,:])
b = [b[i,1] for i in 1:size(b)[1]]
L = 10
Jl = 10
if run_rptbb_x1
    t1 = time_ns()
    obj = solve_problem_X1(A',b,C,d,m,K)
    t2 = time_ns()
end
if run_rptbb_x2
    t1 = time_ns()
    obj = solve_problem_X2(A',b,C,d,α,m,K)
    t2 = time_ns()
end
if run_rptbb_x3
    t1 = time_ns()
    x_opt, obj_opt, depth = rpt_bb_somol_X3(A',b,C,d,c,m,K,δ,use_lmi)
    t2 = time_ns()
end
# println(obj, " ", (t2 - t1)*10^(-9))
# total_time = (t2-t1)*10^(-9)
# push!(obj_vals_total, -obj_opt)
# push!(times_total, total_time)
# if run_rptbb_x1 || run_rptbb_x2
#     push!(tree_depths_total, depth)
# end


# instance 5a
run_rptbb_x1a = true
run_rptbb_x2a = false
A_mat = CSV.read("../Data/SOMOL/RPTproblem11aAA.csv", DataFrame, header=false)
b_mat = CSV.read("../Data/SOMOL/RPTproblem11abb.csv", DataFrame, header=false)
A_mat = Matrix(A_mat[:,:])
b_mat = Matrix(b_mat[:,:])
times, obj_vals = [], []
i = 1
while i < 5*n
    A = A_mat[:,i:i+n-1]
    t1 = 0
    t2 = 0
    obj = 0
    if run_rptbb_x1a
        t1 = time_ns()
        obj = solve_problem_X1(A',b,C,d,m,K)
        t2 = time_ns()
    end
    if run_rptbb_x2a
        t1 = time_ns()
        obj = solve_problem_X2(A',b,C,d,α,m,K)
        t2 = time_ns()
    end

    total_time = (t2-t1)*10^(-9)
    push!(times,total_time)
    push!(obj_vals,obj)
    global i += n
end
if run_rptbb_x1a || run_rptbb_x2a
    push!(obj_vals_total, mean(obj_vals))
    push!(times_total, mean(times))
end


results = DataFrame("Instance"=>1:length(obj_vals_total), "Obj_Val"=>obj_vals_total, "Time"=>times_total)
display(results)
